"""Numerical and isolation checks for the external parent scorer."""

import math
import unittest

import torch
from torch.nn import functional as F

from atlas_runtime.loop_reference import score
from external.executors.creative_source_interventions import CONDITIONS, measure_case, render, matched_positions


class CausalPrefixSum(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix_calls = []

    def forward(self, input_ids, use_cache, return_dict, logits_to_keep=0):
        self.prefix_calls.append(input_ids[0].tolist())
        assert return_dict and not use_cache
        cumulative = input_ids.cumsum(dim=-1).to(torch.float32) * 0.125
        vocab_weights = torch.tensor([0.0, -1.0, 0.5, 1.0])
        logits = cumulative.unsqueeze(-1) * vocab_weights
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return {"logits": logits}


class ParentObservationTest(unittest.TestCase):
    def test_numeric_reference_alignment_and_only_supplied_cells_are_called(self):
        model = CausalPrefixSum()
        reference = [2, 1, 3]
        inputs = {"00": [3, 0], "01": [1, 0, 3], "11": [1, 3, 0, 2]}
        for keep_tail in (False, True):
            with self.subTest(keep_tail=keep_tail):
                model.prefix_calls.clear()
                row = {"reference_token_ids": reference, "conditions": {condition: {"input_token_ids": prefix}
                                                                      for condition, prefix in inputs.items()},
                       "copy_screen": {"positions_absent_from_sources_and_common": [0, 2]}}
                self.assertEqual(measure_case(model, row, score, keep_tail), 4)
                self.assertEqual(model.prefix_calls, [prefix + reference[:-1] for prefix in inputs.values()])
                self.assertNotIn("10", row["conditions"])
                for condition, prefix in inputs.items():
                    expected = []
                    for i, actual in enumerate(reference):
                        factor = sum(prefix + reference[:i]) * 0.125
                        log_probs = F.log_softmax(torch.tensor([0.0, -factor, 0.5 * factor, factor]), dim=0)
                        expected.append(float(log_probs[actual]))
                    readout = row["conditions"][condition]
                    for actual, wanted in zip(readout["token_log_probs"], expected):
                        self.assertAlmostEqual(actual, wanted, places=7)
                    self.assertAlmostEqual(readout["mean_log_prob_absent"], math.fsum(expected[::2]) / 2)

    def test_rendering_preserves_common_structure_and_original_inserts(self):
        history = "\tH-source\n"
        outline = "P-source"
        baseline = render(history, outline, "00")
        for condition in CONDITIONS:
            with self.subTest(condition=condition):
                rendered = render(history, outline, condition)
                self.assertEqual(history in rendered, condition[0] == "1")
                self.assertEqual(outline in rendered, condition[1] == "1")
                self.assertEqual(rendered.replace(history, "").replace(outline, ""), baseline)

    def test_exact_four_token_support_marks_full_span_only(self):
        self.assertEqual(matched_positions([0, 1, 2, 3, 4, 5], [8, 1, 2, 3, 4, 9], 4), [1, 2, 3, 4])
        self.assertEqual(matched_positions([0, 1, 2, 3, 4, 5], [8, 1, 2, 3, 9, 4], 4), [])


if __name__ == "__main__":
    unittest.main()
