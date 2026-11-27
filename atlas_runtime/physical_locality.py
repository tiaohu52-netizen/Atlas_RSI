"""Read paired full conditional laws under one strongly bound physical weight intervention."""
from fractions import Fraction
import hashlib

import numpy as np
import torch

from .continuation_locality import evaluate
from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .stream_training_loss import _call, _logits
from .target_shift_radius import cost_curve, log_probabilities
from .transfer_fit import fixed_parent
from .weight_coordinates import WeightCoordinates


def _external_targets(parent, edited, row, radii):
    costs = (log_probabilities(parent)-log_probabilities(edited)).tolist()
    report = cost_curve(costs, row["reference_weights"], radii)
    if "comparison_weights" in row:
        other = cost_curve(costs, row["comparison_weights"], [])
        def normalized(weights):
            w = {int(i): Fraction(n) for i,n in weights.items()}
            total = sum(w.values())
            return {i: n/total for i,n in w.items()}
        a, b = normalized(row["reference_weights"]), normalized(row["comparison_weights"])
        distance = sum(abs(a.get(i,0)-b.get(i,0)) for i in a.keys()|b.keys())/2
        worst = cost_curve(costs, row["reference_weights"], [distance])["balls"][0]
        if Fraction(other["nominal"]["fraction"]) > Fraction(worst["mean"]["fraction"]):
            raise ArithmeticError("alternate target law exceeds the computed extremum")
        report["comparison"] = {"mean":other["nominal"], "tv_from_reference":str(distance),
                                "worst_mean_at_that_distance":worst["mean"]}
    return report


@torch.no_grad()
def measure(loaded, req, device):
    edit = req["edit"]
    base = edit["expected_base_digest"]
    if edit.get("expected_weight_chain", base) != base:
        raise ValueError("physical locality requires the declared parent")
    model = loaded.model
    cases = req["cases"]
    if not cases or len({row["name"] for row in cases}) != len(cases):
        raise ValueError("supply distinct named starting histories")
    results = {}
    forwards = 0
    with fixed_parent(loaded, req["fingerprint_chunk_bytes"], base), isolate_torch_rng(model):
        with WeightCoordinates(model, edit["axes"], req["tile_elements"], req.get("journal","cpu")) as journal:
            point = edit["candidate_point"]
            zero = [0.]*len(point)
            journal.apply(point)
            candidate = digest(journal.receipts())
            if candidate != edit["expected_candidate_sha256"]:
                raise ValueError("physical intervention differs from supplied identity")
            for row in cases:
                prefix = row["prefix"]
                if not prefix or any(type(i) is not int or i < 0 for i in prefix):
                    raise ValueError("a causal input needs a nonempty token prefix")
                observations = []
                target = None
                def read(suffix):
                    nonlocal forwards, target
                    ids = torch.tensor([prefix+list(suffix)], device=device, dtype=torch.long)
                    vectors = []
                    for state in (zero, point):
                        journal.apply(state)
                        z = _logits(_call(model, {"input_ids": ids}), req.get("output_path"))
                        forwards += 1
                        if z.ndim != 3 or z.shape[:2] != ids.shape:
                            raise ValueError("paired rows need a token-aligned causal LM score tensor")
                        v = z[0,-1].detach().double().cpu().numpy().copy()
                        if not np.isfinite(v).all():
                            raise ValueError("nonfinite measured causal logits")
                        vectors.append(v)
                    p,q = vectors
                    observations.append({"suffix":list(suffix), "parent_scores_sha256":hashlib.sha256(p.astype("<f8").tobytes()).hexdigest(),
                                         "edited_scores_sha256":hashlib.sha256(q.astype("<f8").tobytes()).hexdigest()})
                    if not suffix and "reference_weights" in row:
                        target = _external_targets(p,q,row,req.get("target_radii",[]))
                    return np.exp(p-p.max()).tolist(), np.exp(q-q.max()).tolist()
                result = evaluate(read, req)
                results[row["name"]] = {"prefix":prefix, "continuation":result, "rows":observations,
                                        "target_shift":target}
    return {"parent_sha256":base, "candidate_sha256":candidate, "forward_calls":forwards,
            "parent_restored":True, "emitted_tokens":0, "cases":results,
            "law":"exactly normalized binary64 exp(logit-max), independent full-prefix forward at each visited history"}
