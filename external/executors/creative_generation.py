"""Transformers generation hook for the local cycle penalty measured on existing SFT."""
from transformers import LogitsProcessor

from .creative_repetition_guard import LOOKBACK, WIDTH, continuing_tokens, penalty_patch


class GeneratedCyclePenalty(LogitsProcessor):
    """Apply the frozen cycle_1.5 policy independently to each generated sequence.

    Set prompt_width to the padded input_ids.shape[1] of this generate() call.
    All prompt and padding positions are outside the repetition history.
    """

    def __init__(self, prompt_width: int):
        if prompt_width < 0:
            raise ValueError("prompt_width must be non-negative")
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] - self.prompt_width < 2 * WIDTH:
            return scores
        start = max(self.prompt_width, input_ids.shape[1] - LOOKBACK - WIDTH)
        for row, generated in enumerate(input_ids[:, start:].tolist()):
            continuations = continuing_tokens(generated)
            if continuations:
                indices = list(continuations)
                scores[row, indices] = penalty_patch("cycle_1.5", scores[row, indices])
        return scores
