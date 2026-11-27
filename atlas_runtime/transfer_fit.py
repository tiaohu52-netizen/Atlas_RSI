"""Acquire the local response data once, including facts needed by later candidate solvers."""
from contextlib import contextmanager
import math

from .cooperative_lineage import digest
from .loop_graph_profile import suspend_graph
from .model_identity import state_sha256
from .parameter_edit import ParameterEditRestoreError
from .transfer_gradients import PanelReader, finite_probe, parameter_space, read_panel
from .weight_coordinates import WeightCoordinates
from .weight_study import _volatile_buffers


@contextmanager
def fixed_parent(loaded,chunk,expected):
    model = loaded.model
    before = state_sha256(model,chunk)
    if expected is not None and before!=expected:
        raise ValueError("different physical parent model")
    buffers = _volatile_buffers(model,chunk)
    modes = [(m,m.training) for m in model.modules()]
    try:
        model.eval()
        with suspend_graph(loaded):
            yield before
    finally:
        for m,mode in modes:
            m.training=mode
        if state_sha256(model,chunk)!=before or _volatile_buffers(model,chunk)!=buffers:
            raise ParameterEditRestoreError("stored model state changed during the candidate study")


def acquire(loaded,req,device):
    import torch
    rows,receipt = read_panel(req["fit"])
    source = req["legacy"]
    axes, point = source["axes"], source["candidate"]
    names,indices,space = parameter_space(loaded.model,axes,req.get("expand_parameter",False),req["max_coordinates"])
    tile = req["tile_elements"]
    reader = PanelReader(loaded.model,device,req["microbatch"])
    params = dict(loaded.model.named_parameters(remove_duplicate=False))
    def selected():
        return torch.cat([params[n].detach().reshape(-1)[ix].cpu().double()
                          for n,ix in zip(names,indices,strict=True)])
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],source["base_model_digest"]) as parent:
        base = reader.losses(rows)
        original = selected()
        with WeightCoordinates(loaded.model,axes,tile) as journal:
            journal.apply(point)
            edits = journal.receipts()
            if digest(edits)!=source["candidate_edits_sha256"]:
                raise ValueError("legacy direction differs from its target physical block")
            old = reader.losses(rows)
            displacements = (selected()-original).tolist()
        labels = [("all","position/"+r["group"],"legacy/harmed" if b>a else "legacy/preserved_or_improved")
                  for r,a,b in zip(rows,base,old,strict=True)]
        grads = reader.gradient_panel(rows,labels,names,indices)
        dense_tokens = 0
        if req.get("dense_fit"):
            grads["dense"],dense_tokens = reader.dense_gradient(rows,names,indices)
    if not all(math.isfinite(float(v)) for g in grads.values() for v in g):
        raise ValueError("nonfinite gradient on this surface")
    return dict(parent_sha256=parent, legacy_receipts_sha256=digest(edits),space=space,
                legacy_delta=displacements,gradients={k:g.tolist() for k,g in grads.items()},dense_fit_tokens=dense_tokens,
                fit_receipt=receipt,fit_documents=sorted({r["document"] for r in rows}),
                base_nll=base,old_nll=old,fit_groups=[r["group"] for r in rows],forward_calls=reader.calls,
                backward_calls=reader.backwards,peak_returned_logit_elements=reader.peak_scores)
