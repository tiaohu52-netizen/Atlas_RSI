from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from external.executors.creative_state_operator import DecisionStateAdapter, after_acceptance, paired_loss


class StateOperatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.lm=Qwen2ForCausalLM(Qwen2Config(vocab_size=17,hidden_size=8,intermediate_size=16,
                   num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,tie_word_embeddings=True)).eval()
        self.adapter=DecisionStateAdapter(8,[1,6,11],torch.zeros(8),rank=3)
        self.seq=torch.tensor([[3,7,2,3,5]])

    def test_same_contextual_weights_use_the_actual_visible_state(self):
        hidden=self.lm.base_model(self.seq).last_hidden_state
        a=torch.tensor([1.,0.,0.,0.,0.,0.,0.,0.])
        b=-a
        original=self.lm(self.seq).logits
        with self.adapter.mounted(self.lm,a):
            torch.testing.assert_close(self.lm(self.seq).logits,original)
        torch.nn.init.normal_(self.adapter.output.weight)
        with self.adapter.mounted(self.lm,a):
            updated=self.lm(self.seq).logits
        expected=original.index_add(-1,self.adapter.token_ids,self.adapter(hidden,a))
        torch.testing.assert_close(updated,expected)
        with self.adapter.mounted(self.lm,b):
            self.assertFalse(torch.allclose(updated,self.lm(self.seq).logits))
        torch.testing.assert_close(self.lm(self.seq).logits,original)
        with TemporaryDirectory() as tmp:
            pf=Path(tmp)/"test.safetensors"
            self.adapter.export(pf,"known")
            restored=DecisionStateAdapter.restore(pf,"known")
            torch.testing.assert_close(restored(hidden,a),self.adapter(hidden,a))
            with self.assertRaisesRegex(ValueError,"checkpoint"):
                DecisionStateAdapter.restore(pf,"wrong")

    def test_diagonal_training_gives_opposing_updates(self):
        scores=torch.zeros((2,2),requires_grad=True)
        grad,=torch.autograd.grad(paired_loss(scores,.5),scores)
        self.assertTrue(torch.all(grad.diag()<0))
        self.assertTrue(torch.all(grad.flip(1).diag()>0))
        shifted=scores.detach()+torch.tensor([10.,-4.])[:,None]
        torch.testing.assert_close(paired_loss(scores,.5),paired_loss(shifted,.5))
        # The interaction term cancels column constants; the row term still notices a lost side.
        self.assertGreater(paired_loss(scores+torch.tensor([0.,4.]),.5),paired_loss(scores,.5))
        self.assertLess(paired_loss(scores-grad,.5),paired_loss(scores,.5))
        with self.assertRaises(ValueError):
            paired_loss(torch.empty(2,1),.5)

    def test_accepted_plan_is_the_actual_preceding_reply(self):
        messages=after_acceptance(["first","second"],"question","the live reply")
        self.assertEqual(messages[-2],{"role":"assistant","content":"the live reply"})
        self.assertNotIn("the live reply",messages[1]["content"])


if __name__=="__main__":
    unittest.main()
