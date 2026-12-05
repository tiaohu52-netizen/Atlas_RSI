"""Run ONNX graphs and their referenced external tensors via the optional ONNX evaluator."""
import math
from pathlib import Path

from .base import EXECUTION_READY, Loaded, ModelAdapter, execution_declaration


def _varint(stream):
    value = 0
    for shift in range(0, 70, 7):
        b = stream.read(1)
        if not b:
            raise EOFError
        value |= (b[0] & 127) << shift
        if b[0] < 128:
            return value
    raise ValueError("invalid protobuf varint")


def _has_model_fields(path):
    # Protobuf fields may occur in any order. Seek past payloads without loading weights.
    if not path.is_file():
        return False
    size = path.stat().st_size
    have_ir = have_graph = False
    with path.open("rb") as stream:
        try:
            while stream.tell() < size:
                tag = _varint(stream)
                field, wire = tag >> 3, tag & 7
                if not field:
                    return False
                if wire == 0:
                    value = _varint(stream)
                    have_ir |= field == 1 and value > 0
                elif wire in (1, 2, 5):
                    length = _varint(stream) if wire == 2 else {1:8, 5:4}[wire]
                    if length > size - stream.tell():
                        return False
                    have_graph |= field == 7 and wire == 2 and length > 0
                    stream.seek(length, 1)
                else:
                    return False
                if have_ir and have_graph:
                    return True
        except (EOFError, OSError, ValueError):
            pass
    return False


class _Graph:
    def __init__(self, graph):
        from onnx.reference import ReferenceEvaluator
        self.runner = ReferenceEvaluator(graph)
        stored = {w.name for w in graph.graph.initializer}
        self.inputs = [v for v in graph.graph.input if v.name not in stored]

    def examples(self, options):
        import numpy as np
        import torch
        from onnx.helper import tensor_dtype_to_np_dtype

        remaining = options.get("max_input_elements")
        if remaining is not None and (type(remaining) is not int or remaining < 1):
            raise ValueError("max_input_elements must be a positive integer")
        supplied = options.get("input_shapes", {})
        base, other = {}, {}
        for v in self.inputs:
            spec = v.type.tensor_type
            if not spec.HasField("shape") and v.name not in supplied:
                raise ValueError(f"runtime shape needed for ONNX input {v.name}")
            shape = supplied.get(v.name, [d.dim_value if d.HasField("dim_value") else 1 for d in spec.shape.dim])
            if any(type(n) is not int or n < 0 for n in shape) or (remaining is not None and math.prod(shape) > remaining):
                raise ValueError(f"ONNX input {v.name} shape exceeds the input budget")
            if remaining is not None:
                remaining -= math.prod(shape)
            dtype = tensor_dtype_to_np_dtype(spec.elem_type)
            if dtype.name == "bfloat16":
                a = torch.zeros(shape, dtype=torch.bfloat16)
            else:
                a = torch.from_numpy(np.zeros(shape, dtype=dtype))
            base[v.name], other[v.name] = a, torch.ones_like(a)
        return base, other, "ONNX graph input types and dimensions"

    def forward(self, **kwargs):
        import torch
        feeds = {}
        for k, v in kwargs.items():
            v = torch.as_tensor(v).detach().cpu()
            if v.dtype == torch.bfloat16:
                import ml_dtypes
                feeds[k] = v.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
            else:
                feeds[k] = v.numpy()
        result = dict(zip(self.runner.output_names, self.runner.run(None, feeds), strict=True))
        for name, value in result.items():
            if getattr(getattr(value, "dtype", None), "name", None) == "bfloat16":
                import numpy as np
                result[name] = torch.from_numpy(np.asarray(value).view(np.uint16)).view(torch.bfloat16)
        return result


class OnnxAdapter(ModelAdapter):
    name = "onnx"
    kinds = ("onnx:",)
    capabilities = ("forward",)
    summary = "使用 ONNX 参考执行器读取计算图及外部权重"
    execution = execution_declaration(EXECUTION_READY, surface=["forward"])

    def claims_artifact(self, location):
        return _has_model_fields(Path(location))

    def load(self, spec, device="cpu", **kw):
        import onnx
        from onnx.external_data_helper import ExternalDataInfo, uses_external_data, load_external_data_for_model

        if str(device) != "cpu":
            raise NotImplementedError(f"ONNX reference evaluator executes on CPU, requested {device}")
        _, location = self.claims(spec) or ("", spec)
        path = Path(location)
        from google.protobuf.message import DecodeError
        try:
            graph = onnx.load_model(path, format="protobuf", load_external_data=False)
        except DecodeError as exc:
            raise ValueError(f"cannot decode ONNX graph {path}: {exc}") from exc
        external = sorted({ExternalDataInfo(t).location for t in graph.graph.initializer if uses_external_data(t)})
        try:
            load_external_data_for_model(graph, str(path.parent))
        except onnx.checker.ValidationError as exc:
            raise OSError(f"ONNX external tensor data: {exc}") from exc
        evaluator = _Graph(graph)
        storage = {t.name: dict(shape=list(t.dims), dtype=onnx.TensorProto.DataType.Name(t.data_type))
                   for t in graph.graph.initializer}
        manifest = dict(name=graph.graph.name, n_params=sum(math.prod(t.dims) for t in graph.graph.initializer),
                        initializers=storage, external_files=external)
        manifest["execution"] = self.execution_for_load(device="cpu")
        return Loaded(model=evaluator, manifest=manifest, meta=dict(spec=spec, device="cpu", adapter=self.name,
                      tensor_inputs=True, experiment_inputs=evaluator.examples))
