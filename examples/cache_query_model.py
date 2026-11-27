"""Two independently readable coordinates of a causal attention memory, with an analytic oracle."""
import math

import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class QueryMemoryConfig(PretrainedConfig):
    model_type = "query_memory_specimen"

    def __init__(self, vocab_size=20, width=16, **kwargs):
        super().__init__(**kwargs)
        if vocab_size < 6 or vocab_size % 2 or width < 2:
            raise ValueError("this two-coordinate oracle needs an even vocabulary and at least two features")
        self.vocab_size, self.width = vocab_size, width
        self.tie_word_embeddings = False


class QueryMemoryLM(PreTrainedModel):
    config_class = QueryMemoryConfig
    base_model_prefix = "memory"

    def __init__(self, config):
        super().__init__(config)
        self.keys = nn.Embedding(config.vocab_size, 2 * config.width)
        self.values = nn.Embedding(config.vocab_size, 2 * config.width)
        self.gates = nn.Embedding(config.vocab_size, 2)
        self.register_buffer("signs", torch.tensor([1., -1.]).repeat(config.vocab_size // 2))
        self.post_init()

    def get_input_embeddings(self):
        return self.values

    def forward(self, input_ids=None, past_key_values=None, use_cache=True, **kwargs):
        batch, length = input_ids.shape
        def heads(table):
            return table(input_ids).view(batch, length, 2, self.config.width).transpose(1, 2)
        k, v = heads(self.keys), heads(self.values)
        past = 0
        if past_key_values is not None:
            old_k, old_v = past_key_values[0]
            past = old_k.shape[2]
            k, v = torch.cat((old_k, k), dim=2), torch.cat((old_v, v), dim=2)
        gates = self.gates(input_ids)
        scores = gates.transpose(1, 2).unsqueeze(-1) * k[..., 0].unsqueeze(2)
        query = torch.arange(length, device=k.device) + past
        future = torch.arange(k.shape[2], device=k.device)[None, :] > query[:, None]
        attention = scores.masked_fill(future, -torch.inf).softmax(-1)
        read = (attention @ v)[..., 1].transpose(1, 2)
        scalar = (read * gates).sum(-1)
        return CausalLMOutputWithPast(logits=scalar.unsqueeze(-1)*self.signs,
                                     past_key_values=((k, v),) if use_cache else None)


def specimen(seed, *, vocab_size=20, width=16):
    model = QueryMemoryLM(QueryMemoryConfig(vocab_size=vocab_size, width=width))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.keys.weight.zero_()
        model.values.weight.zero_()
        model.gates.weight.zero_()
        payload = model.values.weight.view(vocab_size, 2, width)[:-3]
        payload[:, :, 0] = 7.
        noise = .08 * (torch.rand((len(payload), 2), generator=generator) - .5)
        payload[:, :, 1] = torch.tensor([1.42, .76]) + noise
        model.gates.weight[-3:] = torch.tensor([[1., 0.], [0., 1.], [1., -1.]])
    return model.eval()


def closed_form_kl(prefix_values, gates, bits):
    """Scalar Python oracle for a one-token query and dimension-wise grouping on this specimen."""
    sums = [0., 0.]
    rounded = [0., 0.]
    for row in prefix_values:
        for h in range(2):
            value = row[h][1]
            sums[h] += value
            if bits[h] is not None:
                scale = max(map(abs, row[h])) / (2**(bits[h]-1)-1)
                value = round(value / scale) * scale
            rounded[h] += value
    length = len(prefix_values) + 1
    s = sum(a*g for a, g in zip(sums, gates)) / length
    t = sum(a*g for a, g in zip(rounded, gates)) / length
    return (s-t)*math.tanh(s) + math.log(math.cosh(t)) - math.log(math.cosh(s))
