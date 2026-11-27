"""Construct an executable specimen from standard ONNX, optionally exposing internal values."""
import os
from pathlib import Path

from .files import save_bytes
from .readouts import spread


def materialize(request):
    import onnx
    from google.protobuf.json_format import ParseDict

    if ("definition" in request) == ("source" in request):
        raise ValueError("provide an ONNX ModelProto definition or a source graph")
    if "definition" in request:
        model = ParseDict(request["definition"], onnx.ModelProto())
        origin = Path(request.get("external_data_dir") or ".").resolve()
        onnx.external_data_helper.load_external_data_for_model(model, str(origin))
    else:
        model = onnx.load(request["source"], format="protobuf")
    graph = model.graph
    public = [v.name for v in graph.output]
    candidates = dict.fromkeys(name for node in graph.node for name in node.output if name and name not in public)
    chosen = request.get("intermediates", [])
    if chosen:
        inferred = onnx.shape_inference.infer_shapes(model)
        types = {v.name:v for v in inferred.graph.value_info if v.HasField("type")}
    else:
        types = {}
    if type(chosen) is int and chosen >= 0:
        available = [name for name in candidates if name in types]
        chosen = [available[i] for i in spread(len(available), min(chosen, len(available)))]
    if not isinstance(chosen, list) or any(name not in candidates or name not in types for name in chosen):
        raise ValueError("each requested intermediate needs a graph value with a declared or inferred type")
    for name in dict.fromkeys(chosen):
        graph.output.append(types[name])
    onnx.checker.check_model(model)
    data = model.SerializeToString(deterministic=True)
    directory = request.get("directory")
    if directory is None:
        from ..paths import project_root
        work = os.environ.get("ATLAS_WORK") or Path(project_root())/"work"
        directory = Path(work)/"constructed"
    path = save_bytes(directory, data, ".onnx")
    return dict(model=str(Path(path).resolve()), original_outputs=public, added_outputs=list(dict.fromkeys(chosen)),
                graph_inputs=[v.name for v in graph.input], graph_nodes=len(graph.node))
