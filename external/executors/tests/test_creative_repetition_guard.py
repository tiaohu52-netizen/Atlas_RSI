import unittest

import torch

from external.executors.creative_repetition_guard import continuing_tokens, penalized_indices, penalty_patch


class RepeatGuardTests(unittest.TestCase):
    def test_activation_requires_two_nonoverlapping_generated_windows(self):
        window = list(range(8))
        self.assertEqual(continuing_tokens(window + [19] + window[:-1]), ())
        self.assertEqual(continuing_tokens(window + [19] + window), (19,))
        self.assertEqual(continuing_tokens([7] * 15), ())
        self.assertEqual(continuing_tokens([7] * 16), (7,))

    def test_prompt_matches_do_not_activate_local_rule(self):
        window = list(range(8))
        self.assertEqual(penalized_indices("cycle_1.5", window + [19], window), ())
        self.assertIn(19, penalized_indices("global_1.1", window + [19], window))

    def test_local_patch_is_bounded_and_sign_independent(self):
        logits = torch.tensor([-1., 0., 1.])
        torch.testing.assert_close(penalty_patch("cycle_1.5", logits), logits - 1.5)
        torch.testing.assert_close(penalty_patch("global_1.1", logits), torch.tensor([-1.1, 0., 1. / 1.1]))
