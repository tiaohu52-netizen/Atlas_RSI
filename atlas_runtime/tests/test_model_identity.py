import unittest

import torch

from atlas_runtime.model_identity import sampled_values, state_sha256


class ModelIdentityTest(unittest.TestCase):
    def test_full_identity_sees_tails_aliases_buffers_and_noncontiguous_views(self):
        model = torch.nn.Linear(8, 4, bias=False)
        model.register_buffer("transposed", model.weight.detach().transpose(0, 1))
        model.register_buffer("epoch", torch.tensor(1))
        first = state_sha256(model, 3)
        self.assertEqual(first, state_sha256(model, 1024))
        old_sample = sampled_values(model.weight).clone()
        with torch.no_grad():
            model.weight[-1, -1] += 1
        changed = state_sha256(model, 16)
        self.assertNotEqual(first, changed)
        self.assertTrue(torch.equal(old_sample, sampled_values(model.weight)))
        model.transposed = model.transposed.clone()
        self.assertNotEqual(changed, state_sha256(model, 16))
        self.assertTrue(
            torch.equal(sampled_values(model.transposed), model.transposed.float().reshape(-1)[:8])
        )

    def test_invalid_budget_is_rejected(self):
        for budget in (0, -1, True):
            with self.assertRaises(ValueError):
                state_sha256(torch.nn.Linear(2, 2), budget)
