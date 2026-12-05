import unittest

import torch

from external.executors import creative_context_evidence as evidence


class ContextEvidenceTests(unittest.TestCase):
    def test_zero_and_identical_histories_preserve_full_distribution(self):
        logits = torch.tensor([[1., -2., .7], [5., 0., 3.]])
        p = logits.log_softmax(-1)
        other = logits.flip(-1).log_softmax(-1)
        torch.testing.assert_close(evidence.tilt(p, other, 0.), p)
        torch.testing.assert_close(evidence.tilt(p, p, 1.), p)

    def test_evidence_keeps_support_and_bounds_the_change_in_odds(self):
        full = torch.tensor([[20., -30., 2.]]).log_softmax(-1)
        recent = torch.tensor([[-5., 25., 2.]]).log_softmax(-1)
        q = evidence.tilt(full, recent, .5)
        self.assertTrue(torch.isfinite(q).all())
        torch.testing.assert_close(q.exp().sum(-1), torch.ones(1))
        shift = (q - full).flatten()
        self.assertLessEqual(float(shift.max() - shift.min()), 1.00001)
        self.assertGreater(float(shift[0]), float(shift[1]))

    def test_selector_keeps_the_parent_if_each_gain_costs_another_outcome(self):
        scores = {"0": {"pair_rate": .5, "matched_nll": 3.},
                  "0.5": {"pair_rate": .75, "matched_nll": 3.1},
                  "1": {"pair_rate": .25, "matched_nll": 2.8}}
        self.assertEqual(evidence.choose_strength(scores), "0")
        scores["0.25"] = {"pair_rate": .5, "matched_nll": 2.9}
        self.assertEqual(evidence.choose_strength(scores), "0.25")


if __name__ == "__main__":
    unittest.main()
