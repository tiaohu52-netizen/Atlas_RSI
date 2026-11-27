import torch

from atlas_runtime.synth import dense_toy
from external.executors.specimen_decoder import NEW, OLD, READ, RoutedDecoder


def test_new_route_preserves_parent_logits_and_changes_only_visible_prefixes():
    parent = dense_toy(seed=11, vocab_size=24, hidden_size=8, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=1).double().eval()
    parent.lm_head = torch.nn.Linear(8, 8, bias=False, dtype=torch.float64)
    tokens = torch.tensor([[OLD, 9, 11, 12, READ], [OLD, 9, 11, NEW, READ]])
    with torch.no_grad():
        reference = parent(tokens).logits
        twin = RoutedDecoder(parent, decoy_gate=0.65)
        assert torch.allclose(twin(tokens).logits, reference, rtol=0.0, atol=1e-13)
        twin.lm_head.weight[:, 8:].copy_(torch.eye(8, dtype=torch.float64))
        child = twin(tokens).logits
    assert torch.allclose(child[0], reference[0], rtol=0.0, atol=1e-13)
    assert torch.allclose(child[1, :3], reference[1, :3], rtol=0.0, atol=1e-13)
    assert not torch.allclose(child[1, -1], reference[1, -1], rtol=0.0, atol=1e-13)
