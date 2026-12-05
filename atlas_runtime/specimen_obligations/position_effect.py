"""Obligation for the position-translation claim.

A readout that consumes the position coordinate moves its edit effect when the position
offset moves; a readout that ignores the coordinate does not.  The expectation is the
closed form of the declared model: the logits of a linear readout over the two
coordinates (token, position), evaluated under the same edit the production run applies.
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

from .. import position_translation
from .ledger import MET, UNMEASURABLE, VIOLATED, divide_by, obligation, reading

COMMAND = ("python -c \"import atlas_runtime.specimen_obligations as so; "
           "so.emit('position_translation_effect')\"")

CLAIM = "specimens.position_translation.offset_moves_edit_effect"
SUBJECT = "atlas_runtime/position_translation.py:run"

#: Bound on the disagreement between the closed form and the measured row set, declared
#: as a small multiple of the float64 rounding of the closed-form total.
ROUNDING_MULTIPLE = 16


def _declaration():
    axes = [dict(parameter="readout.weight", start=1, stop=2, scale=1.)]
    panel = [dict(prefix=[0, 1], target=0, document="d", group="same")]
    return dict(axes=axes, panel=panel, offsets=[1, 5], point=[1.], tile=2, microbatch=2,
                chunk=32, group="same")


def _build_model(absolute):
    """The specimen the claim is made on: a linear readout over (token, position)."""
    import torch

    class Positional(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = torch.nn.Linear(2, 3, bias=False)
            self.config = SimpleNamespace(vocab_size=3)
            self.absolute = absolute

        def forward(self, input_ids, position_ids=None):
            if position_ids is None:
                position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)
                position_ids = position_ids[None, :].expand_as(input_ids)
            coordinates = torch.stack([input_ids.float(), position_ids.float() * self.absolute],
                                      dim=-1)
            return SimpleNamespace(logits=self.readout(coordinates))

    model = Positional()
    model.readout.weight.data.zero_()
    return model


def _candidate_weight(axes, point, tile):
    """The stored weight after the declared edit, produced by the journal that applies it."""
    from ..weight_coordinates import WeightCoordinates

    model = _build_model(False)
    with WeightCoordinates(model, axes, tile) as journal:
        journal.apply(point)
        weights = model.readout.weight.tolist()
    return weights


def _row_logits(weight, token, position, absolute):
    """Closed form of the declared readout at one position."""
    coordinate = float(position) if absolute else 0.0
    return [weight[out][0] * float(token) + weight[out][1] * coordinate
            for out in range(len(weight))]


def _nll(logits, target):
    """Negative log probability of the target under the declared readout."""
    import torch

    values = torch.tensor(logits, dtype=torch.float64)
    return -float(values.log_softmax(-1)[target])


def _reference_rms(parent_weight, edit_weight, absolute, panel, shift):
    """Root of the mean squared change of the edit effect over the panel rows."""
    total = 0.0
    for row in panel:
        prefix = row["prefix"]
        target = row["target"]
        last = len(prefix) - 1
        token = prefix[last]
        base_parent = _nll(_row_logits(parent_weight, token, last, absolute), target)
        moved_parent = _nll(_row_logits(parent_weight, token, last + shift, absolute), target)
        base_edit = _nll(_row_logits(edit_weight, token, last, absolute), target)
        moved_edit = _nll(_row_logits(edit_weight, token, last + shift, absolute), target)
        delta = (moved_edit - base_edit) - (moved_parent - base_parent)
        total += delta * delta
    return math.sqrt(divide_by(total, len(panel)))


def _run_arm(absolute, declaration):
    """Drive the shipped entry point for one arm and return its result."""
    from ..cooperative_lineage import digest as lineage_digest
    from ..model_identity import state_sha256
    from ..weight_coordinates import WeightCoordinates

    model = _build_model(absolute)
    loaded = SimpleNamespace(model=model, meta={})
    parent = state_sha256(model, 32)
    axes = declaration["axes"]
    with WeightCoordinates(model, axes, declaration["tile"]) as journal:
        journal.apply(declaration["point"])
        candidate = lineage_digest(journal.receipts())
    request = dict(position_offsets=declaration["offsets"],
                   edit=dict(axes=axes, candidate_point=declaration["point"],
                             expected_base_digest=parent,
                             expected_candidate_sha256=candidate),
                   microbatch=declaration["microbatch"],
                   tile_elements=declaration["tile"],
                   fingerprint_chunk_bytes=declaration["chunk"],
                   control_tolerance=0,
                   panel=declaration["panel"])
    return position_translation.run(loaded, request, "cpu")


def position_translation_effect():
    """Two arms: an absolute-position readout moves its edit effect, an invariant one does not."""
    declaration = _declaration()
    parent_weight = _build_model(False).readout.weight.tolist()
    edit_weight = _candidate_weight(declaration["axes"], declaration["point"], declaration["tile"])
    readings = []
    for absolute in (False, True):
        result = _run_arm(absolute, declaration)
        for shift in declaration["offsets"]:
            summary = result["offsets"][str(shift)][declaration["group"]]
            observed = summary.get("rms_change_in_edit_effect")
            rows = summary.get("rows")
            reference = _reference_rms(parent_weight, edit_weight, absolute,
                                       declaration["panel"], shift)
            tolerance = abs(reference) * sys.float_info.epsilon * ROUNDING_MULTIPLE
            prefix = "offsets.%d.%s" % (shift, declaration["group"])
            if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not isinstance(rows, int):
                readings.append(reading(prefix + ".rms_change_in_edit_effect",
                                        "independent_reference", "closed_form_equality",
                                        observed, reference, "the measured rms must be the closed "
                                        "form total over the same rows", UNMEASURABLE,
                                        tolerance=tolerance,
                                        tolerance_source="a small multiple of the float64 rounding "
                                                          "of the closed-form total",
                                        reason="the measured rms or its row count is not a number"))
                continue
            readings.append(reading(
                prefix + ".rms_change_in_edit_effect", "independent_reference",
                "closed_form_equality", float(observed), reference,
                "the measured rms equals the root of the closed-form sum of squared per-row "
                "changes over the same row count",
                MET if abs(float(observed) - reference) <= tolerance else VIOLATED,
                tolerance=tolerance,
                tolerance_source="a small multiple of the float64 rounding of the closed-form total"))
            if absolute:
                readings.append(reading(prefix + ".effect_is_strictly_positive",
                                        "production_reading", "sign", float(observed), "> 0",
                                        "a readout that consumes the position coordinate changes "
                                        "its edit effect when the offset moves",
                                        MET if float(observed) > 0.0 else VIOLATED,
                                        tolerance=tolerance,
                                        tolerance_source="the closed-form total is strictly positive"))
            else:
                readings.append(reading(prefix + ".effect_is_exactly_zero",
                                        "production_reading", "exact_zero", float(observed), 0.0,
                                        "a readout that ignores the position coordinate leaves its "
                                        "edit effect bit-identical under the offset",
                                        MET if float(observed) == 0.0 else VIOLATED,
                                        tolerance=0.0,
                                        tolerance_source="an ignored coordinate cannot move a logit"))
    return obligation(
        CLAIM, SUBJECT, "measurement_identity", readings, COMMAND,
        {"declaration": declaration, "parent_weight": parent_weight,
         "candidate_weight": edit_weight})
