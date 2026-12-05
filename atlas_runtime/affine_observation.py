"""Extract affine models of actual module rows and check their rational outputs on real activations."""
from collections import defaultdict

import torch

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .linear_equivalence import number, wire
from .loop_graph_profile import suspend_graph
from .model_identity import state_sha256
from .parameter_edit import ParameterEditRestoreError
from .specimens.affine_switching import affine_representations, apply_affine, unobserved_affine_form
from .specimens.input_trees import bind_inputs
from .weight_coordinates import WeightCoordinates
from .weight_study import _volatile_buffers


def _coefficients(module, rows, layout):
    w = module.weight.detach()
    if w.ndim != 2 or not w.is_floating_point() or layout not in ("out_in","in_out"):
        raise ValueError("declare the storage layout of a floating affine matrix")
    w = w if layout == "out_in" else w.T
    if not rows or len(set(rows))!=len(rows) or any(type(i) is not int or not 0<=i<w.shape[0] for i in rows):
        raise ValueError("supply distinct in-range output row indices")
    bias = getattr(module,"bias",None)
    if bias is not None and tuple(bias.shape)!=(w.shape[0],):
        raise ValueError("declared bias differs from output dimension")
    return {str(i):w[i].cpu().tolist()+[bias[i].item() if bias is not None else 0] for i in rows}


@torch.no_grad()
def extract(loaded, req, device):
    model = loaded.model
    module = model.get_submodule(req["module"])
    rows, layout = req["rows"], req["weight_layout"]
    cases, arms, initial = req["cases"],req["arms"],req["initial"]
    if not cases or not isinstance(arms,dict) or initial not in arms:
        raise ValueError("declare observation cases, parameter arms and their initial arm")
    expected_edits = req.get("expected_edits_sha256",{})
    if not expected_edits.keys()<=arms.keys():
        raise ValueError("frozen edit receipts must name declared arms")
    tile = req.get("fingerprint_chunk_bytes",1024*1024)
    parent = state_sha256(model,tile)
    if req.get("expected_parent_sha256",parent)!=parent:
        raise ValueError("affine experiment expected a different stored parent")
    mutable = _volatile_buffers(model,tile)
    def verify():
        if state_sha256(model,tile)!=parent or _volatile_buffers(model,tile)!=mutable:
            raise ParameterEditRestoreError("affine observation did not restore the parent model state")
    maps, observations, receipts = {},defaultdict(list),{}
    observed_inputs = []
    calls = 0
    try:
        with suspend_graph(loaded), WeightCoordinates(model,req["axes"],req["tile_elements"], req.get("journal","disk")) as path:
            for arm,point in arms.items():
                path.apply(point)
                maps[arm] = _coefficients(module,rows,layout)
                receipts[arm] = path.receipts()
                if arm in expected_edits and digest(receipts[arm]) != expected_edits[arm]:
                    raise ValueError("stored edit differs from the frozen arm receipt")
                for case in cases:
                    hits = 0
                    sample = []
                    visit = case.get("visit",1)
                    if type(visit) is not int or visit<1:
                        raise ValueError("module visit starts at one")
                    position = tuple(case["position"])
                    def hook(_,args,result):
                        nonlocal hits
                        hits += 1
                        if hits == visit:
                            x,y = args[0][position],result[position]
                            if x.ndim!=1 or y.ndim!=1:
                                raise ValueError("position must select one affine input and output vector")
                            sample.append((x.detach().cpu().tolist(), y[rows].detach().cpu().tolist(), str(y.dtype)))
                    handle = module.register_forward_hook(hook)
                    try:
                        values,_,_,_,bind = bind_inputs(case["inputs"],case["inputs"],device,preserve_scalars=False)
                        run = (getattr(loaded,"meta",None) or {}).get("experiment_call") or model
                        with isolate_torch_rng(model):
                            calls += 1
                            run(**bind(values),**case.get("constants",{}))
                    finally:
                        handle.remove()
                    if not sample:
                        raise ValueError("requested module visit absent from the measured forward")
                    x,y,dtype = sample[0]
                    if "alternative_output" in req:
                        observed_inputs.append(x)
                    exact = apply_affine(maps[arm],x)
                    errors = [abs(exact[str(i)]-number(v)) for i,v in zip(rows,y)]
                    observations[arm].append(dict(input_sha256=digest(x),input_width=len(x),output_dtype=dtype,
                        visited=hits, backend=y, exact=[wire(exact[str(i)]) for i in rows],
                        maximum_absolute_error=float(max(errors))))
        verify()
    except BaseException as exc:
        try:
            verify()
        except BaseException as suspect:
            raise ParameterEditRestoreError("could not verify parent after affine observation") from suspect
        raise
    left,right = affine_representations(maps,initial)
    extra = {}
    if "alternative_output" in req:
        key = str(req["alternative_output"])
        if key not in maps[initial]:
            raise ValueError("alternative_output must refer to an observed output coordinate")
        form = unobserved_affine_form(observed_inputs)
        extra["interpolation"] = dict(**form, measured_rows=len(observed_inputs), output=key)
        if form["coefficients"] is not None:
            alt_maps = {k:dict(v) for k,v in maps.items()}
            for arm in arms:
                alt_maps[arm][key] = [wire(number(x)+number(j)) for x,j in zip(maps[arm][key],form["coefficients"])]
            extra["alternative"],_ = affine_representations(alt_maps,initial)
    if "directory" in req:
        from .specimens.linear_model import save_definition
        definitions = {"left":left, "right":right}
        if "alternative" in extra:
            definitions["alternative"] = extra["alternative"]
        extra["artifacts"] = {k:save_definition(req["directory"],v,
                dict(parent_state=parent,module=req["module"],output_rows=rows,
                     representation=k,arm_receipts_sha256=digest(receipts)))
                              for k,v in definitions.items()}
    return dict(left=left,right=right,observations=dict(observations),edits=receipts,**extra,
                state_sha256=parent,forward_calls=calls, module=req["module"], output_rows=rows,
                representation_scope="fixed module input under absolute selection of the declared affine parameter arms")
