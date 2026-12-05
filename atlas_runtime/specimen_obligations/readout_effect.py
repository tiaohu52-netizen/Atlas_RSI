"""Obligation for the quantised-readout claim.

The two declared code matrices differ only in the sign of one output row, so the decoded
weight differs only by the sign of that row's vector.  The squared logit error of a
zero-reference readout is the mean of the per-output squared projections, and squaring
makes it even in that row's sign: the mean square must be identical across the two arms,
strictly positive, and equal to the mean square recomputed from the decoded weight.
"""

from __future__ import annotations

import sys

from ..specimens import quantized_readout as readout
from .ledger import MET, UNMEASURABLE, VIOLATED, divide_by, obligation, reading

COMMAND = ("python -c \"import atlas_runtime.specimen_obligations as so; "
           "so.emit('quantized_readout_sign_symmetry')\"")

CLAIM = "specimens.quantized_readout.sign_symmetric_logit_error"
SUBJECT = "atlas_runtime/specimens/quantized_readout.py:compare"


def _declaration():
    return dict(bits=3, group=2, flipped_output=1, direction=[[1, 0], [1, 0]],
                flipped=[[1, 0], [-1, 0]], inputs=[[[2.0, 0.0]], [[0.25, 1.0]]])


def _tensors(codes, bits):
    import torch

    packed = readout.pack_codes(torch.tensor(codes, dtype=torch.int8), bits)
    return dict(packed=packed, scales=torch.ones(2, 1))


def _weight(tensors, shape, bits, group):
    codes = readout.unpack_codes(tensors["packed"], bits, shape)
    return readout.decode(codes, tensors["scales"], group)


def _row_sign_flip(left, right, flipped):
    """True when the second weight agrees on every row but negates the flipped one."""
    for index, row in enumerate(left):
        for column, value in enumerate(row):
            other = right[index][column]
            if index == flipped:
                if other != -value:
                    return False
            elif other != value:
                return False
    return True


def _mean_square(inputs, weight, grid):
    """Sum of squares and element count of the deployed shift, from the decoded weight."""
    deployed = readout.activation_grid(inputs, grid.get("activation_bits")) @ weight.T
    values = deployed.double().tolist()
    total = 0.0
    count = 0
    for row in values:
        for unit in row:
            for value in unit:
                total += value * value
                count += 1
    return total, count


def quantized_readout_sign_symmetry():
    """A one-row sign flip of the codes must leave the squared logit error unchanged."""
    import torch

    declaration = _declaration()
    parent = torch.zeros(2, 2)
    inputs = torch.tensor(declaration["inputs"])
    logits = inputs @ parent.T
    bits, group = declaration["bits"], declaration["group"]
    grid = dict(group=group, bits=bits)
    shape = tuple(parent.shape)
    arms = [_tensors(declaration["direction"], bits), _tensors(declaration["flipped"], bits)]
    metrics = [readout.compare(inputs, parent, logits, arm, grid)[0] for arm in arms]
    weights = [_weight(arm, shape, bits, group) for arm in arms]
    plain = [weight.tolist() for weight in weights]
    flipped = declaration["flipped_output"]
    symmetry = _row_sign_flip(plain[0], plain[1], flipped)
    left = metrics[0].get("logit_mse")
    right = metrics[1].get("logit_mse")
    readings = [
        reading("packed.row_sign_flip_reaches_the_decoded_weight", "production_reading",
                "exact_zero", symmetry, True,
                "the two declared code matrices differ only in the sign of one output row, so "
                "decoding must carry that difference into that row alone",
                MET if symmetry else VIOLATED),
    ]
    if left is None or right is None:
        readings.append(reading("differential.logit_mse_between_sign_arms",
                                "independent_reference", "bit_exact_float", left, right,
                                "the squared logit error is even in the flipped row's sign",
                                UNMEASURABLE,
                                reason="the readout reported no logit mean square"))
        readings.append(reading("sign_arms.logit_mse_is_strictly_positive", "production_reading",
                                "sign", left, "> 0",
                                "a nonzero code cannot reproduce a zero reference exactly",
                                UNMEASURABLE, reason="the readout reported no logit mean square"))
        return obligation(CLAIM, SUBJECT, "measurement_identity", readings, COMMAND,
                          {"declaration": declaration, "metrics": metrics})
    readings.append(reading("differential.logit_mse_between_sign_arms",
                            "independent_reference", "bit_exact_float", left, right,
                            "the squared logit error is the mean of the per-output squared "
                            "projections, which is even in the flipped row's sign, so both arms "
                            "must report the same mean square",
                            MET if left == right else VIOLATED))
    readings.append(reading("sign_arms.logit_mse_is_strictly_positive", "production_reading",
                            "sign", left, "> 0",
                            "a nonzero code cannot reproduce a zero reference exactly",
                            MET if left > 0.0 else VIOLATED))
    total, count = _mean_square(inputs, weights[0], grid)
    reference = divide_by(total, count)
    tolerance = abs(reference) * sys.float_info.epsilon * 16
    readings.append(reading("differential.logit_mse_from_decoded_weight",
                            "independent_reference", "bit_exact_float", left, reference,
                            "the reported mean square must be the squared deployed shift "
                            "recomputed from the decoded weight over the same elements",
                            MET if abs(left - reference) <= tolerance else VIOLATED,
                            tolerance=tolerance,
                            tolerance_source="a small multiple of the float64 rounding of the "
                                             "recomputed mean square"))
    return obligation(CLAIM, SUBJECT, "measurement_identity", readings, COMMAND,
                      {"declaration": declaration, "metrics": metrics,
                       "decoded_weight": plain, "recomputed_mean_square": reference})
