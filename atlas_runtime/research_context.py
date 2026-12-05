"""Identify the selected model and input independently of any research operation."""
import hashlib
import json
import os
from pathlib import Path

from .adapters import registry


#: hf 适配器声明的主写法（惰性求值，见 _hf_scheme）。
_HF_SCHEME = None


def _hf_scheme():
    """hf 适配器**自己声明**的写法（``kinds[0]``）。

    从注册表自索引读：适配器依赖缺失时读的是**静态源码声明**（不 import 依赖），
    所以本模块不需要 transformers 也能拿到前缀——行为与原来逐字一致。
    惰性求值：import 本模块不牵动适配器装载（重库只在真用到时导入）。
    """
    global _HF_SCHEME
    if _HF_SCHEME is None:
        from . import adapters
        for row in adapters.self_index():
            detail = (row.get("extensions") or {}).get("adapter") or {}
            if str(detail.get("name") or "") == "hf":
                kinds = tuple(str(k) for k in detail.get("kinds") or ())
                if kinds:
                    _HF_SCHEME = kinds[0]
                    break
        if _HF_SCHEME is None:
            raise ValueError("hf 适配器没有声明任何写法（kinds 为空），前缀无从读出")
    return _HF_SCHEME


def _local(model,base=None):
    if not isinstance(model,str) or not model:
        return None
    scheme=_hf_scheme()
    text=model[len(scheme):] if model.startswith(scheme) else model
    path=Path(text).expanduser()
    if base and not path.is_absolute():
        path=Path(base)/path
    try:
        return path.resolve() if path.exists() else None
    except OSError:
        return None


def canonical_model(model,base=None):
    path=_local(model,base)
    if path is None:
        return model
    scheme=_hf_scheme()
    return (scheme if model.startswith(scheme) else "")+str(path)


def checkpoint_fingerprint(model):
    """Fingerprint actual source contents, independent of absolute path and directory timestamps."""
    path=_local(model)
    if path is None:
        return None
    h=hashlib.sha256(b"atlas-checkpoint-files-v1\0")
    files=sorted(path.rglob("*")) if path.is_dir() else [path]
    count=0
    for item in files:
        if item.is_symlink() and item.is_dir():
            return None
        if not item.is_file():
            continue
        # Hub metadata and caches are not execution inputs of a checkpoint. Retain
        # all ordinary model/config/implementation files, including unknown formats.
        relative=item.relative_to(path) if path.is_dir() else Path("file")
        if any(k in (".git","__pycache__",".cache") for k in relative.parts):
            continue
        name=relative.as_posix().encode("utf8")
        h.update(len(name).to_bytes(8,"big"))
        h.update(name)
        with item.open("rb") as f:
            h.update(hashlib.file_digest(f,"sha256").digest())
        count+=1
    return "sha256:"+h.hexdigest() if count else None


def frame_fingerprint(frame):
    # Dict order is observable inside Python forward calls.
    wire=json.dumps(frame,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
    return "sha256:"+hashlib.sha256(b"atlas-forward-frame-v1\0"+wire).hexdigest()


def load_context(root, workspace, supplied=None):
    if supplied is not None and not isinstance(supplied,str):
        context=dict(supplied)
        base=Path(workspace)
        source="request"
    else:
        configured=supplied or os.environ.get("ATLAS_RESEARCH_CONTEXT")
        path=Path(configured) if configured else Path(root)/"atlas-context.json"
        if not path.is_absolute():
            path=Path(workspace)/path
        if not path.is_file() and not configured:
            return {},None
        context=json.loads(path.read_bytes())
        base=path.parent
        source=str(path)
    if not isinstance(context,dict):
        raise ValueError("research context must describe the selected object")
    context=context.copy()
    if "model" in context:
        if not isinstance(context["model"],str) or not context["model"].strip():
            raise ValueError("invalid context model")
        context["model"]=canonical_model(context["model"],base)
        measured=checkpoint_fingerprint(context["model"]) if not context.get("session") else None
        if context.get("checkpoint") and context["checkpoint"]!=measured and not context.get("session"):
            raise ValueError("selected checkpoint contents are unavailable or no longer match the pinned digest")
        if measured:
            context["checkpoint"]=measured
    if "text" in context:
        if "frame" in context or not isinstance(context["text"],str) or not context.get("model"):
            raise ValueError("select a tokenizing model and one text or forward frame")
        from transformers import AutoTokenizer
        location = registry.declared_location("hf", context["model"])
        tokenizer=AutoTokenizer.from_pretrained(location,local_files_only=True)
        context["frame"]={"input_ids":tokenizer(context["text"])["input_ids"]}
    if "frame" in context:
        # The native JSON task serializer orders map keys. Fingerprint the actual wire frame.
        context["frame"]=json.loads(json.dumps(context["frame"],sort_keys=True,allow_nan=False))
        context["frame_id"]=frame_fingerprint(context["frame"])
    return context,source
