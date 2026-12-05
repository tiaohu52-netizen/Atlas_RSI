"""atlas_runtime.adapters.synth -- 合成夹具（CPU、零依赖；门禁与自检用）"""
from __future__ import annotations

import os
from typing import Optional

from ..declaration import declare
from .base import EXECUTION_READY, Loaded, ModelAdapter, RowSource, execution_declaration


class SynthAdapter(ModelAdapter):
    name = "synth"
    kinds = ("synth:",)
    summary = "合成稠密/MoE/复制机制夹具（CPU、零下载）"
    synthetic = True
    capabilities = ("readout",)
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "logits"])

    @staticmethod
    def _factories():
        """synth 模块里**实际存在**的夹具工厂（名字由模块自己给，不在这里抄一份名单）。"""
        from .. import synth
        return {n[:-len("_toy")]: getattr(synth, n) for n in dir(synth)
                if n.endswith("_toy") and callable(getattr(synth, n))}

    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        kind = self.location_of(spec) or ""
        factories = self._factories()
        if kind not in factories:
            raise KeyError(
                "合成夹具 %r 不存在（spec %r；synth 模块现有工厂: %s）"
                % (kind, spec, ", ".join(sorted(factories)) or "(无)"))
        model = factories[kind](**kw)
        model = model.to(device).eval()
        man = declare(model, name="synth-%s" % kind, extra={"spec": spec, "device": device,
                                                            "adapter": self.name,
                                                            "synthetic": True})
        man["execution"] = self.execution_for_load(device=device)
        attachment = self.attachment(model, man)
        return Loaded(model=model, manifest=man,
                      meta={"name": "synth-%s" % kind, "spec": spec, "device": device},
                      roles=man.get("roles") or {}, row_source=self.row_source(),
                      attachment=attachment)

    def row_source(self) -> Optional[RowSource]:
        return None
