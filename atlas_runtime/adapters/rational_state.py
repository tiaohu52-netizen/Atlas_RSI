"""Adapter for portable exact rational models and their ordered intervention surfaces."""
import json
from pathlib import Path

from .base import Loaded, ModelAdapter
from ..specimens.linear_model import ExactModel, FORMAT


class RationalStateAdapter(ModelAdapter):
    name = "rational_state"
    kinds = ("rational_state:",)
    capabilities = ("forward",)
    synthetic = True
    summary = "以精确有理数执行已声明的状态迁移与读出"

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
            except (ValueError,UnicodeError):
                return False
        return isinstance(doc,dict) and doc.get("format")==FORMAT

    def load(self,spec,device="cpu",**kw):
        _,path = self.claims(spec) or ("",spec)
        doc = json.loads(Path(path).read_bytes())
        if doc.get("format")!=FORMAT:
            raise ValueError("expected an exact linear state model declaration")
        model=ExactModel(doc["representation"])
        return Loaded(model=model,manifest=dict(name=Path(path).stem,state_dimension=model.size),
                      meta=dict(spec=spec,adapter=self.name,device="cpu",synthetic=True,
                                representation_source=doc.get("source")))
