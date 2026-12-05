"""Check a declared correspondence between a resident model and a numerical ONNX graph."""
import hashlib
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .cooperative_measure import isolate_torch_rng
from .loop_graph_profile import suspend_graph
from .model_identity import _byte_chunks, state_sha256
from .cooperative_lineage import digest
from .specimens.readouts import child
from .weight_coordinates import WeightCoordinates
from .weight_study import _volatile_buffers


def _accumulate(a, b, tile, *, baseline=None):
    if a.shape!=b.shape or a.size==0 or not all(np.issubdtype(x.dtype,np.floating) for x in (a,b)):
        raise ValueError("corresponding outputs need matching nonempty floating shapes")
    operands=[a,b] if baseline is None else [a,b,*baseline]
    if any(x.shape!=a.shape or not np.issubdtype(x.dtype,np.floating) for x in operands):
        raise ValueError("the reference and edited output coordinates must have the same shape")
    terms=[]
    largest=0.
    equal=0
    for values in np.nditer(operands,flags=["external_loop","buffered"],order="C",buffersize=tile,
                              op_flags=[["readonly"]]*len(operands),op_dtypes=[np.float64]*len(operands)):
        x,y=values[:2]
        if baseline is not None:
            x,y=x-values[2],y-values[3]
        difference=x-y
        if not np.isfinite(difference).all():
            raise ValueError("nonfinite or incompatible output reading")
        largest=max(largest,float(np.abs(difference).max()))
        equal+=int((difference==0).sum())
        square=float(np.dot(difference,difference))
        if not math.isfinite(square):
            raise ArithmeticError("squared output discrepancy exceeds binary64")
        terms.append(square)
    return dict(elements=a.size,numerically_equal=equal,max_abs=largest,squared_error=math.fsum(terms))


def _digest(path):
    with Path(path).open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
        return "sha256:"+h.hexdigest()


def _weight_identity(parameter,array,tile):
    native=parameter.detach()
    sample_dtype=native.new_empty(0).cpu().numpy().dtype
    if array.dtype!=sample_dtype or tuple(native.shape)!=array.shape:
        raise ValueError("stored graph initializer shape or dtype differs from the mapped parameter")
    model_hash,graph_hash=hashlib.sha256(),hashlib.sha256()
    for block in _byte_chunks(native,tile*native.element_size()):
        model_hash.update(block)
    for block in np.nditer(array,flags=["external_loop","buffered"],order="C",buffersize=tile):
        graph_hash.update(block.tobytes(order="C"))
    if graph_hash.digest()!=model_hash.digest():
        raise ValueError("stored graph initializer differs from the mapped parameter")
    return "sha256:"+graph_hash.hexdigest()


def _check_inputs(feeds,ports):
    from onnx import helper
    symbols={}
    for name,value in feeds.items():
        declared=ports[name].type
        if declared.HasField("optional_type"):
            declared=declared.optional_type.elem_type
        if not declared.HasField("tensor_type"):
            raise ValueError(f"this comparison needs an ONNX tensor input for {name}")
        tensor=declared.tensor_type
        if np.dtype(helper.tensor_dtype_to_np_dtype(tensor.elem_type))!=value.dtype:
            raise ValueError(f"ONNX input dtype mismatch at {name}")
        if tensor.HasField("shape"):
            dims=tensor.shape.dim
            if len(dims)!=value.ndim:
                raise ValueError(f"ONNX input rank mismatch at {name}")
            for dim,size in zip(dims,value.shape):
                if (dim.HasField("dim_value") and dim.dim_value!=size or dim.HasField("dim_param")
                        and symbols.setdefault(dim.dim_param,size)!=size):
                    raise ValueError(f"ONNX input dimension mismatch at {name}")


@torch.no_grad()
def compare(loaded, req, device):
    import onnx
    from onnx import helper,numpy_helper
    from onnx.reference import ReferenceEvaluator
    from .parameter_edit import ParameterEditRestoreError

    model=loaded.model
    axes, points=req["axes"],req["points"]
    if not points or not req["cases"]:
        raise ValueError("supply interventions and input cases")
    bindings=req["parameter_map"]
    if set(bindings)!={a["parameter"] for a in axes} or len(set(bindings.values()))!=len(bindings):
        raise ValueError("each distinct intervened parameter needs one distinct graph initializer")
    chunk=req["tile_elements"]
    if type(chunk) is not int or chunk<=0:
        raise ValueError("positive tile_elements required")
    tolerance=float(req["output_tolerance"])
    effect_tol=float(req["effect_tolerance"])
    if not all(math.isfinite(x) and x>=0 for x in (tolerance,effect_tol)):
        raise ValueError("comparison tolerances must be finite and nonnegative")
    graph_file=req["graph"]
    proto_hash=_digest(graph_file)
    if "expected_graph_sha256" in req and proto_hash!=req["expected_graph_sha256"]:
        raise ValueError("different graph file")
    graph=onnx.load(graph_file)
    onnx.checker.check_model(graph)
    resolved="sha256:"+hashlib.sha256(graph.SerializeToString(deterministic=True)).hexdigest()
    if req.get("expected_resolved_sha256",resolved)!=resolved:
        raise ValueError("different graph or external tensor data")
    params=dict(model.named_parameters(remove_duplicate=False))
    stored={p.name:p for p in graph.graph.initializer}
    ports={p.name:p for p in graph.graph.input}
    inputs=req["input_map"]
    required={k for k,v in ports.items() if k not in stored and not v.type.HasField("optional_type")}
    feeds_declared=set(inputs.values())
    if (len(feeds_declared)!=len(inputs) or feeds_declared & set(bindings.values()) or
            not feeds_declared<=ports.keys() or not required<=feeds_declared|set(bindings.values())):
        raise ValueError("map model arguments to distinct declared ONNX inputs and supply every required input")
    expected=req.get("expected_edits_sha256",{})
    if not expected.keys()<=points.keys():
        raise ValueError("frozen edit receipts must name submitted interventions")
    binding_rows=[]
    for name, port in bindings.items():
        if port not in stored:
            raise ValueError(f"mapped parameter needs an existing ONNX initializer: {port}")
        raw=numpy_helper.to_array(stored[port])
        bits=_weight_identity(params[name],raw,chunk)
        if port not in ports:
            graph.graph.input.append(helper.make_tensor_value_info(port,stored[port].data_type,list(raw.shape)))
        binding_rows.append(dict(parameter=name,initializer=port,shape=list(raw.shape),stored_bytes_sha256=bits))
    installed_graph="sha256:"+hashlib.sha256(graph.SerializeToString(deterministic=True)).hexdigest()
    interpreter=ReferenceEvaluator(graph,optimized=False)
    identity=state_sha256(model,chunk)
    if req.get("expected_base_digest",identity)!=identity:
        raise ValueError("the model differs from its frozen state")
    volatile=_volatile_buffers(model,chunk)
    def state_versions():
        versions=[]
        for name,tensor in (*model.named_parameters(),*model.named_buffers()):
            if torch.is_inference(tensor):
                h=hashlib.sha256()
                for part in _byte_chunks(tensor.detach(),chunk):
                    h.update(part)
                version=h.digest()
            else:
                version=tensor._version
            versions.append((name,id(tensor),version))
        return versions
    cases=[]
    edits={}
    baseline_forwards=intervention_forwards=0
    try:
        with suspend_graph(loaded), WeightCoordinates(model,axes,chunk,req.get("journal","disk")) as journal:
            for case in req["cases"]:
                arguments={k:torch.as_tensor(v,device=device) for k,v in case["inputs"].items()}
                if arguments.keys()!=inputs.keys():
                    raise ValueError("every graph input needs the corresponding model input")
                feeds={port:arguments[k].detach().cpu().numpy() for k,port in inputs.items()}
                _check_inputs(feeds,ports)
                fixed=req.get("kwargs",{})
                def native_read():
                    before=state_versions()
                    try:
                        with isolate_torch_rng(model):
                            run=(getattr(loaded,"meta",None) or {}).get("experiment_call") or model
                            value=run(**{k:v.clone() for k,v in arguments.items()},**deepcopy(fixed))
                    finally:
                        if state_versions()!=before:
                            raise ParameterEditRestoreError("model forward changed registered state during graph comparison")
                    for key in req["output_path"]:
                        value=child(value,key)
                    # The next parameter intervention may mutate underlying storage.
                    return value.detach().cpu().numpy().copy()
                def graph_read(override):
                    return np.asarray(interpreter.run([req["graph_output"]],{k:v.copy() for k,v in
                                      (feeds|override).items()})[0]).copy()
                journal.apply([0.]*len(axes))
                left,right=native_read(),graph_read({})
                baseline_forwards+=1
                measurements={}
                for name,point in points.items():
                    journal.apply(point)
                    writes=digest(journal.receipts())
                    if writes!=edits.setdefault(name,writes) or writes!=expected.get(name,writes):
                        raise ValueError("physical edit differs from the frozen intervention")
                    override={port:params[n].detach().cpu().numpy() for n,port in bindings.items()}
                    # Consume the frozen port values before any native forward could mutate an alias.
                    other,changed=graph_read(override),native_read()
                    intervention_forwards+=1
                    measurements[name]=dict(output=_accumulate(changed,other,chunk),
                        effect=_accumulate(changed,other,chunk,baseline=(left,right)),
                        native_effect=_accumulate(changed,left,chunk),graph_effect=_accumulate(other,right,chunk),
                        control_without_edit=_accumulate(changed,right,chunk))
                cases.append(dict(id=case["id"],shape=list(left.shape),baseline=_accumulate(left,right,chunk),
                                  interventions=measurements))
    finally:
        try:
            restored=state_sha256(model,chunk)==identity and _volatile_buffers(model,chunk)==volatile
        except BaseException as exc:
            raise ParameterEditRestoreError("could not verify model state after graph comparison") from exc
        if not restored:
            raise ParameterEditRestoreError("model state differs after the graph comparison")
    absolute=max([case["baseline"]["max_abs"] for case in cases]+
                 [r["output"]["max_abs"] for case in cases for r in case["interventions"].values()])
    effect=max(r["effect"]["max_abs"] for case in cases for r in case["interventions"].values())
    control=max(r["control_without_edit"]["max_abs"] for case in cases for r in case["interventions"].values())
    discriminating={}
    for name in points:
        observed=[c["interventions"][name] for c in cases]
        # If the graph ignores the edit, its effect is exactly zero, even if its baseline has roundoff.
        discriminating[name]=dict(unmodified_graph_effect_error=max(v["native_effect"]["max_abs"] for v in observed),
                distinguishable=any(v["native_effect"]["max_abs"]>effect_tol for v in observed))
    return dict(scope="submitted inputs, weights, interventions, graph and precision",cases=cases,bindings=binding_rows,
        instrumented_graph_sha256=installed_graph,edits_sha256=edits,unmodified_graph_controls=discriminating,
        graph_file_sha256=proto_hash,resolved_sha256=resolved,graph_nodes=len(graph.graph.node),base_sha256=identity,
        within_tolerances=absolute<=tolerance and effect<=effect_tol,max_output_error=absolute,
        max_effect_error=effect,unmodified_graph_control_error=control,output_tolerance=tolerance,
        effect_tolerance=effect_tol,native_forwards=baseline_forwards+intervention_forwards,
        graph_forwards=baseline_forwards+intervention_forwards,baseline_elements=sum(x["baseline"]["elements"] for x in cases))
