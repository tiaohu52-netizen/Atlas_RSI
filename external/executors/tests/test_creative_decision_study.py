import json
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from external.executors import creative_decision_study as study


PANEL = Path(__file__).resolve().parents[3] / "fixtures/specimen_lab/creative-decisions-zh.json"


class CreativeDecisionTests(unittest.TestCase):
    def test_sparse_readout_recovers_full_vocab_logprob_and_gradient(self):
        base = torch.tensor([[1., 2., 4., 0.], [0., -1., 1., 3.]])
        edited = torch.tensor([1, 3])
        target = torch.tensor([3, 2])
        delta = torch.tensor([[.2, -.3], [1., 2.]], requires_grad=True)
        dense = (base.index_add(1, edited, delta).log_softmax(1)
                 .gather(1, target[:, None]).flatten())
        sparse = study.edited_token_logp(
            base[:, edited], base[:, [0, 2]].logsumexp(1),
            base.gather(1, target[:, None]).flatten(), torch.tensor([1, -1]), delta)
        torch.testing.assert_close(sparse, dense)
        torch.testing.assert_close(torch.autograd.grad(dense.sum(), delta)[0],
                                   torch.autograd.grad(sparse.sum(), delta)[0])

    def test_a_pair_requires_both_contexts_to_win_and_rejects_ties(self):
        self.assertFalse(study.pair_passes([.7, -.2]))
        self.assertFalse(study.pair_passes([0., .2]))
        self.assertFalse(study.pair_passes([.7]))
        self.assertTrue(study.pair_passes([.1, .2]))

    def test_cached_response_positions_match_a_full_edited_causal_forward(self):
        torch.manual_seed(1)
        config = Qwen2Config(vocab_size=16, hidden_size=16, intermediate_size=24,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
        model = Qwen2ForCausalLM(config).eval()
        prefix, answer = [1, 5, 7], [3, 9, 13]
        edited = torch.tensor([3, 13])
        row_of = torch.full((16,), -1, dtype=torch.long)
        row_of[edited] = torch.arange(2)
        readout = study.Readout(16, 2, rank=2, cap=2.)
        with torch.no_grad():
            readout.up.weight.normal_()
            choice = study.observe(model, prefix, answer, edited, row_of)
            hidden = model.model(torch.tensor([prefix + answer])).last_hidden_state[0]
            logits = model.lm_head(hidden).index_add(1, edited, readout(hidden)).log_softmax(1)
            expected = logits[[2, 3, 4], answer].mean()
            torch.testing.assert_close(choice.score(readout), expected)

    def test_followup_receives_the_actual_chat_while_direct_prose_cannot_see_it(self):
        panel = json.loads(PANEL.read_text(encoding="utf-8"))
        case = panel["cases"][-1]
        advice = "我刚提出的另一种办法"
        direct = study.turns(case, 0, "prose", panel["followup"])
        follow = study.turns(case, 0, "followup", panel["followup"], advice=advice)
        self.assertEqual(follow[-2], {"role": "assistant", "content": advice})
        self.assertEqual(follow[-1]["content"], panel["followup"])
        self.assertNotIn(advice, str(direct))
        for messages in (direct, follow):
            self.assertNotIn(case["sides"][1]["fact"], str(messages))
            self.assertNotIn(case["sides"][0]["chat"][0], str(messages))
            self.assertNotIn(case["readback"][0], str(messages))
        with self.assertRaises(ValueError):
            study.turns(case, 0, "followup", panel["followup"])


if __name__ == "__main__":
    unittest.main()
