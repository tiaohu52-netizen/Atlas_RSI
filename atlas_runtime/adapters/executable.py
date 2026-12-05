"""Executable local artifacts for controlled studies; each identifies its own file format."""

import json
import math
from pathlib import Path
import zipfile
from collections.abc import Mapping

from .base import EXECUTION_READY, Loaded, ModelAdapter, execution_declaration
from ..specimens.active import FORMAT, NEWTON_FORMAT, NUMERIC_FORMAT, Surface, predict
from ..specimens.numeric import anchored_chebyshev, basis, evaluate
from ..specimens.envelope import EnvelopeModel, FORMAT as ENVELOPE_FORMAT


class PolynomialModel:
    def __init__(self, declaration):
        if declaration.get("format") not in (FORMAT, NEWTON_FORMAT, NUMERIC_FORMAT):
            raise ValueError("unrecognized specimen format")
        self.axes = tuple(declaration["axes"])
        if any(not isinstance(a, str) or not a for a in self.axes) or len(set(self.axes)) != len(self.axes):
            raise ValueError("invalid specimen axes")
        self.coefficients = {}
        width = None
        for term in declaration["terms"]:
            mask = self.mask(term["axes"])
            vector = tuple(map(float, term["coefficient"]))
            if (mask in self.coefficients or not vector or not all(map(math.isfinite, vector))
                    or (width is not None and len(vector) != width)):
                raise ValueError("invalid or inconsistent specimen coefficient")
            self.coefficients[mask] = vector
            width = len(vector)
        if 0 not in self.coefficients:
            raise ValueError("specimen needs a measured reference value")
        self.readout = declaration["readout"]
        self.token_targets = declaration.get("reference", {}).get("token_targets")
        rule = declaration.get("basis", "newton")
        if rule not in ("newton", "endpoint_chebyshev"):
            raise ValueError(f"unknown polynomial basis {rule!r}")
        self.basis = anchored_chebyshev if rule == "endpoint_chebyshev" else basis
        self.continuous = tuple(declaration.get("continuous_axes", ()))
        if not set(self.continuous) <= set(self.axes):
            raise ValueError("unknown continuous specimen axis")
        self.terms = {tuple(int(bool(mask & (1 << i))) for i in range(len(self.axes))): vector
                      for mask, vector in self.coefficients.items()}
        for row in declaration.get("refinements", []):
            orders = row["orders"]
            if not orders.keys() <= set(self.axes) or any(
                type(n) is not int or n < 1 or (n > 1 and a not in self.continuous) for a, n in orders.items()
            ):
                raise ValueError("invalid Newton orders")
            powers = tuple(orders.get(a, 0) for a in self.axes)
            v = tuple(map(float, row["coefficient"]))
            if not powers or max(powers) < 2 or powers in self.terms or len(v) != width or not all(map(math.isfinite, v)):
                raise ValueError("invalid Newton coefficient")
            self.terms[powers] = v

    def mask(self, active):
        if len(set(active)) != len(active):
            raise ValueError("repeated axis")
        return sum(1 << self.axes.index(a) for a in active)

    def forward(self, active):
        if isinstance(active, Mapping):
            return self.predict_levels(active)
        return predict(self.coefficients, self.mask(active))

    def predict_levels(self, levels):
        if not levels.keys() <= set(self.axes):
            raise ValueError("unknown specimen axis")
        point = tuple(float(levels.get(a, 0)) for a in self.axes)
        if any(not 0 <= x <= 1 or (x not in (0, 1) and a not in self.continuous) for a, x in zip(self.axes, point)):
            raise ValueError("input outside the specimen coordinate domain")
        return evaluate(self.terms, point, len(self.coefficients[0]), self.basis)

    def atlas_experiment_surface(self, options):
        from ..specimens.readouts import saved_projection
        if "token_targets" in options and options["token_targets"] != self.token_targets:
            raise ValueError("these position bindings need original logits and target IDs; the saved specimen has different readouts")
        readout, columns = saved_projection(self.readout, options, len(self.coefficients[0]))
        reference = {"source": "fitted specimen", "active": []}
        if self.token_targets is not None:
            reference["token_targets"] = self.token_targets
        calls = 0
        def observe(inputs):
            nonlocal calls
            calls += 1
            values = self.forward(inputs)
            return values if columns is None else tuple(values[i] for i in columns)
        return Surface(self.axes, observe, reference, readout,
                       lambda: calls, self.continuous, observe if self.continuous else None)


class PolynomialAdapter(ModelAdapter):
    name = "polynomial"
    kinds = ("polynomial:", "multilinear:")
    synthetic = True
    capabilities = ("forward",)
    summary = "在声明的输入坐标和读数上重放由实测构造的模型"
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "readout"])

    def claims_artifact(self, location):
        path = Path(location)
        if not path.is_file():
            return False
        with path.open("rb") as f:
            if not f.read(64).lstrip().startswith(b"{"):
                return False
            f.seek(0)
            try:
                doc = json.load(f)
            except (ValueError, UnicodeError):
                return False
        return isinstance(doc, dict) and doc.get("format") in (FORMAT, NEWTON_FORMAT, NUMERIC_FORMAT, ENVELOPE_FORMAT)

    def load(self, spec, device="cpu", **kw):
        _, path = self.claims(spec) or ("", spec)
        doc = json.loads(Path(path).read_bytes())
        if doc.get("format") == ENVELOPE_FORMAT:
            model = EnvelopeModel(doc)
            count = model.scalar_parameters
        else:
            model = PolynomialModel(doc)
            count = sum(len(v) for v in model.terms.values())
        manifest = dict(name=Path(path).name, axes=list(model.axes), n_params=count)
        manifest["execution"] = self.execution_for_load(device="cpu")
        return Loaded(model=model, manifest=manifest,
                      meta=dict(spec=spec, adapter=self.name, synthetic=True, fitted_specimen=True, device="cpu"))


class TorchScriptAdapter(ModelAdapter):
    name = "torchscript"
    kinds = ("torchscript:",)
    capabilities = ("forward",)
    summary = "通过序列化计算图装载 TorchScript 模型"
    execution = execution_declaration(EXECUTION_READY, surface=["forward"])

    def claims_artifact(self, location):
        path = Path(location)
        if not path.is_file() or not zipfile.is_zipfile(path):
            return False
        try:
            with zipfile.ZipFile(path) as archive:
                files = archive.namelist()
        except (OSError, zipfile.BadZipFile):
            return False
        return any(n.endswith("/constants.pkl") for n in files) and any("/code/" in n for n in files)

    def load(self, spec, device="cpu", **kw):
        import torch
        _, path = self.claims(spec) or ("", spec)
        model = torch.jit.load(str(path), map_location=device).eval()
        manifest = dict(name=Path(path).name, n_params=sum(p.numel() for p in model.parameters()),
                        forward_schema=str(model.forward.schema))
        manifest["execution"] = self.execution_for_load(device=str(device))
        return Loaded(model=model, manifest=manifest, meta=dict(spec=spec, adapter=self.name, device=str(device)))


class ExportedProgramAdapter(ModelAdapter):
    name = "torch_export"
    kinds = ("torch_export:",)
    capabilities = ("forward",)
    summary = "执行已导出的 PyTorch 图，沿用图保存的输入结构"
    execution = execution_declaration(EXECUTION_READY, surface=["forward"])

    def claims_artifact(self, location):
        path = Path(location)
        if not path.is_file() or not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if {"serialized_exported_program.json", "serialized_state_dict.pt"} <= names:
                return True
            return any(n.endswith("/archive_format") and archive.read(n) == b"pt2"
                       and any(m.startswith(n[:-len("archive_format")]+"models/") and m.endswith(".json")
                               for m in names) for n in names if archive.getinfo(n).file_size <= 16)

    def load(self, spec, device="cpu", **kw):
        import inspect
        import torch
        from ..specimens.input_trees import variation

        _, path = self.claims(spec) or ("", spec)
        loader = getattr(getattr(torch, "export", None), "load", None)
        if not callable(loader):
            raise NotImplementedError("this PyTorch installation does not provide torch.export.load")
        with Path(path).open("rb") as f:
            program = loader(f)
        model = program.module().to(device)
        meta = dict(spec=spec, adapter=self.name, device=str(device))
        if program.example_inputs is not None:
            args, kwargs = program.example_inputs
            signature = inspect.signature(model.forward)
            bound = dict(signature.bind(*args, **kwargs).arguments)
            meta["experiment_inputs"] = (bound, variation(bound), "saved graph example inputs")
            positional = tuple(signature.bind_partial(*args).arguments)
            def execute(**values):
                pos = tuple(values.pop(k) for k in positional)
                return model(*pos, **values)
            meta["experiment_call"] = execute
        manifest = dict(name=Path(path).name, forward_schema=str(inspect.signature(model.forward)),
                        n_params=sum(p.numel() for p in model.parameters()))
        manifest["execution"] = self.execution_for_load(device=str(device))
        return Loaded(model=model, manifest=manifest, meta=meta)
