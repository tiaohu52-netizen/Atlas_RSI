from types import SimpleNamespace
import unittest

import torch

from external.executors.creative_generation import GeneratedCyclePenalty
from external.executors.creative_repetition_guard import Penalize


class GeneratedCyclePenaltyTests(unittest.TestCase):
    def test_standard_processor_matches_the_audited_arm_on_every_step(self):
        prefix = list(range(1, 12))
        phrase = list(range(3, 11))
        body = phrase + [14] + phrase + [6, 9] + list(range(17)) * 8
        reference = Penalize([(SimpleNamespace(prefix=prefix), "cycle_1.5")], len(prefix))
        processor = GeneratedCyclePenalty(prompt_width=len(prefix))
        penalized = False
        for n in range(len(body) + 1):
            ids = torch.tensor([prefix + body[:n]])
            scores = torch.arange(18).float()[None, :]
            expected = reference(ids, scores.clone())
            actual = processor(ids, scores.clone())
            torch.testing.assert_close(actual, expected)
            penalized |= not torch.equal(expected, scores)
        self.assertTrue(penalized)

    def test_reordering_a_batch_does_not_share_other_rows_generated_history(self):
        phrase = list(range(3, 11))
        prior = [4] * 8
        ids = torch.tensor([prior + phrase + [2] + phrase, prior + list(range(17))])
        scores = torch.zeros(2, 20)
        rule = GeneratedCyclePenalty(prompt_width=len(prior))
        out = rule(ids, scores.clone())
        self.assertEqual(out[0, 2].item(), -1.5)
        self.assertTrue(torch.equal(out[1], scores[1]))
        torch.testing.assert_close(rule(ids.flip(0), scores.clone()), out.flip(0))
