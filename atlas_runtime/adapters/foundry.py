"""将 ``foundry:<id>`` 解析为 HF 模型工件，再交给现有的装载与测量流程。

  * 来源：``Atlas/foundry/artifacts/<id>``（可用 ``ATLAS_FOUNDRY_DIR`` 覆盖）；
  * 出处：manifest 里带 ``fictional=True`` 与规格 id / digest / axes。

支持的 spec：
  * ``foundry:<id>``            —— 工件目录名（如 ``fictional_0000``）
  * ``foundry:<目录或 spec.json>`` —— 显式位置；spec.json 会按 ``meta.id`` 找工件
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..declaration import declare
from .base import EXECUTION_READY, Loaded, ModelAdapter, RowSource, execution_declaration


def _artifact_roots() -> List[Path]:
    """先查显式目录和产物目录，再查项目附近的模型工件。"""
    env = os.environ.get("ATLAS_FOUNDRY_DIR")
    if env and env.strip():
        return [Path(env).expanduser()]
    from ..paths import project_root
    repo = project_root()
    work = os.environ.get("ATLAS_WORK")
    roots = [Path(work) / "foundry" / "artifacts"] if work else []
    return [*roots,
            repo.parent / "foundry" / "artifacts",
            repo / "foundry" / "artifacts",
            repo / "fixtures" / "foundry" / "artifacts"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError("虚构模型规格 %s 不是合法 JSON：%s" % (path, exc)) from exc


def _post_norm_forward(self, hidden_states, attention_mask=None, position_ids=None,
                       past_key_values=None, use_cache=False, cache_position=None,
                       position_embeddings=None, **kwargs):
    """Post-norm decoder 前向：norm 在**残差相加之后**。

    与 producer 的 `_post_norm_decoder_forward` 是同一语义的两份独立实现——
    生产者不得被 atlas_runtime import，所以这里不共享代码；两边一致性由孪生
    指纹检查（`foundry.axis_realized`）约束。
    """
    residual = hidden_states
    attn_out = self.self_attn(hidden_states, position_embeddings=position_embeddings,
                              attention_mask=attention_mask, past_key_values=past_key_values,
                              cache_position=cache_position, **kwargs)
    hidden_states = attn_out[0] if isinstance(attn_out, tuple) else attn_out
    hidden_states = self.input_layernorm(residual + hidden_states)

    residual = hidden_states
    hidden_states = self.mlp(hidden_states)
    hidden_states = self.post_attention_layernorm(residual + hidden_states)
    return hidden_states


def _norm_bias(artifact: Path) -> Dict[str, "Any"]:
    from safetensors import safe_open

    wanted = ("input_layernorm.bias", "post_attention_layernorm.bias", "model.norm.bias")
    with safe_open(str(artifact / "model.safetensors"), framework="pt", device="cpu") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()
                if key.endswith(wanted)}


def _replace_norm(module, attribute: str, bias: Dict[str, "Any"], prefix: str):
    """把 RMSNorm 换成 LayerNorm：权重沿用，bias 从工件读。

    声明了 layernorm 却没有 bias ⇒ 拒绝装载，而不是装成 RMSNorm 继续跑。
    """
    import torch
    import torch.nn as nn

    old = getattr(module, attribute)
    key = "%s.%s.bias" % (prefix, attribute)
    if key not in bias:
        raise ValueError(
            "工件声明 layernorm，但 %s 缺 bias：生成器未实现该轴，拒绝按 RMSNorm 静默装载"
            % key)
    eps = float(getattr(old, "variance_epsilon", getattr(old, "eps", 1e-6)))
    new = nn.LayerNorm(int(old.weight.shape[0]), eps=eps, elementwise_affine=True)
    with torch.no_grad():
        new.weight.copy_(old.weight)
        new.bias.copy_(bias[key])
    setattr(module, attribute, new.to(old.weight.device, dtype=old.weight.dtype))


def _realize_axes(model, artifact: Path) -> Dict[str, Any]:
    """按工件声明实例化非 Llama 默认语义；返回实际实现的轴（进 provenance）。

    这里只做**实例级**改造：不替换 `LlamaDecoderLayer.forward` 类方法，不改全局
    transformers 状态——同进程里还能装载 pre-norm 模型。
    """
    import types

    config = getattr(model, "config", None)
    declared: Dict[str, Any] = {}
    manifest_path = artifact / "foundry.json"
    if manifest_path.is_file():
        declared = (_read_json(manifest_path).get("realized_axes") or {})
    cfg_kind = str(getattr(config, "norm_kind", "rmsnorm") or "rmsnorm")
    cfg_placement = str(getattr(config, "norm_placement", "pre") or "pre")
    if declared:
        if declared.get("norm_kind", cfg_kind) != cfg_kind or \
                declared.get("norm_placement", cfg_placement) != cfg_placement:
            raise ValueError(
                "工件 %s 的 foundry.json realized_axes=%s 与 config(norm_kind=%s, "
                "norm_placement=%s) 不一致" % (artifact, declared, cfg_kind, cfg_placement))
        norm_kind, placement = str(declared.get("norm_kind", cfg_kind)), str(declared.get("norm_placement", cfg_placement))
    else:
        norm_kind, placement = cfg_kind, cfg_placement
    if norm_kind not in ("rmsnorm", "layernorm"):
        raise ValueError("工件声明了未实现的 norm_kind=%s" % norm_kind)
    if placement not in ("pre", "post"):
        raise ValueError("工件声明了未实现的 norm_placement=%s" % placement)

    realized: Dict[str, Any] = {
        "norm_kind": norm_kind,
        "norm_placement": placement,
        "artifact_manifest": "foundry.json" if declared else "config-only",
    }
    if norm_kind == "layernorm":
        bias = _norm_bias(artifact)
        for index, layer in enumerate(model.model.layers):
            prefix = "model.layers.%d" % index
            _replace_norm(layer, "input_layernorm", bias, prefix)
            _replace_norm(layer, "post_attention_layernorm", bias, prefix)
        _replace_norm(model.model, "norm", bias, "model")
        realized["norm_modules"] = "layer+final"
    if placement == "post":
        for layer in model.model.layers:
            layer.forward = types.MethodType(_post_norm_forward, layer)
        realized["post_norm_binding"] = "instance"
    return realized


def _spec_for(artifact: Path) -> Tuple[Optional[Path], Dict[str, Any]]:
    """工件自己的规格：先看同目录 ``spec.json``，再看 ``<foundry>/specs/<id>.json``。"""
    candidates = [artifact / "spec.json"]
    if artifact.parent.parent:
        candidates.append(artifact.parent.parent / "specs" / ("%s.json" % artifact.name))
    for candidate in candidates:
        if candidate.is_file():
            return candidate, _read_json(candidate)
    return None, {}


class FoundryAdapter(ModelAdapter):
    name = "foundry"
    kinds = ("foundry:",)
    summary = "Atlas 虚构模型（atlas.model_spec/1 铸造的 HF 工件）"
    #: 它是**构造出来的**模型，不是真实 checkpoint；测量仍按真实前向执行。
    synthetic = True
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "logits", "parameters"])

    # ---- 位置解析 ----
    def artifact_path(self, spec: str) -> Path:
        """spec ⇒ 工件目录（不装载）。找不到就显式失败并列出查过的位置。"""
        _, location = self.claims(str(spec)) or ("", str(spec))
        path, _ = self._resolve(location)
        return path

    def _resolve(self, location: str) -> Tuple[Path, Optional[Path]]:
        raw = Path(str(location)).expanduser()
        if raw.is_dir():
            if not (raw / "config.json").is_file():
                raise FileNotFoundError(
                    "%s 不是可装载的 HF 工件（缺 config.json）" % raw)
            spec_path, _ = _spec_for(raw)
            return raw.resolve(), spec_path
        if raw.is_file() and raw.suffix == ".json":
            spec_doc = _read_json(raw)
            spec_id = str((spec_doc.get("meta") or {}).get("id") or raw.stem)
            for root in _artifact_roots():
                candidate = root / spec_id
                if (candidate / "config.json").is_file():
                    return candidate.resolve(), raw.resolve()
            raise FileNotFoundError(
                "规格 %s 指向的虚构模型 %r 不在任何工件根：%s"
                % (raw, spec_id, ", ".join(str(p) for p in _artifact_roots())))
        looked = []
        for root in _artifact_roots():
            candidate = root / str(location)
            looked.append(candidate)
            if (candidate / "config.json").is_file():
                spec_path, _ = _spec_for(candidate)
                return candidate.resolve(), spec_path
        raise FileNotFoundError(
            "找不到虚构模型工件 %r；查过：%s。先铸造（external/producers/"
            "model_foundry.py build|all），或用 ATLAS_FOUNDRY_DIR 指定工件根。"
            % (location, ", ".join(str(p) for p in looked)))

    # ---- 装载（与 hf: 同一条 transformers 路径）----
    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        from transformers import AutoModelForCausalLM

        s = str(spec)
        path, spec_path = self._resolve(self.location_of(s))
        marker = path / "foundry.json"
        state = _read_json(marker).get("specimen_state") if marker.is_file() else None
        if state is not None:
            # These versioned snapshots promise exact file identities, not the
            # sampled declaration fingerprint. Verify before using the producer's IDs.
            for field, filename in (("model_digest", "model.safetensors"), ("config_digest", "config.json")):
                if "sha256:" + _sha256(path / filename) != state[field]:
                    raise ValueError("specimen %s mismatch: %s" % (field, path / filename))
            import torch
            kw.update(local_files_only=True, trust_remote_code=False, use_safetensors=True,
                      attn_implementation="eager", torch_dtype=torch.float32)
        model = AutoModelForCausalLM.from_pretrained(str(path), **kw)
        cfg_name = type(model.config).__name__
        model = model.to(device).eval()
        realized = _realize_axes(model, path)

        spec_doc = _read_json(spec_path) if spec_path else {}
        meta = spec_doc.get("meta") or {}
        spec_id = str(meta.get("id") or path.name)
        foundry = {
            "artifact": str(path),
            "artifact_id": path.name,
            "spec_id": spec_id,
            "spec_path": str(spec_path) if spec_path else "",
            "spec_digest": _sha256(spec_path) if spec_path else "",
            "generator_version": str(meta.get("generator_version") or ""),
            "axes": meta.get("axes") or {},
            "realized_axes": realized,
        }
        man = declare(model, name=spec_id, extra={
            "spec": s, "device": device, "adapter": self.name,
            "hf_config": cfg_name, "fictional": True, "foundry": foundry,
        })
        man["execution"] = self.execution_for_load(device=device)
        synthetic = True
        if state is not None:
            foundry["specimen_state"] = state
            man["weight_hash"] = state["model_digest"]
            man["dtype"] = str(next(model.parameters()).dtype)
            synthetic = not (state["source_kind"] == "local_checkpoint" and state["state"] == "parent")
            man["fictional"] = synthetic
        attachment = self.attachment(model, man)
        return Loaded(model=model, manifest=man,
                      meta={"name": man.get("name", spec_id), "spec": s,
                            "device": device, "hf_config": cfg_name,
                            "adapter": self.name, "synthetic": synthetic,
                            "fictional": synthetic, "artifact": str(path),
                            "foundry": foundry},
                      roles=man.get("roles") or {},
                      row_source=self.row_source_for("foundry:", str(path)),
                      attachment=attachment)

    def row_source_for(self, scheme: str, location: str) -> Optional[RowSource]:
        """工件目录自带 tokenizer 就交出去；没有 ⇒ None（不假装有行集）。"""
        path = Path(str(location)).expanduser()
        if not path.is_dir():
            try:
                path, _ = self._resolve(str(location))
            except FileNotFoundError:
                return None
        if (path / "tokenizer.json").exists() or (path / "tokenizer_config.json").exists():
            return RowSource(tokenizer_path=str(path))
        return None
