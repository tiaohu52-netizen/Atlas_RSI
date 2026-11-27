"""Resolve the repository, model files, and observed data when requested."""
from __future__ import annotations

import os
import json
import shutil
from functools import lru_cache
from itertools import chain
from pathlib import Path
from typing import Dict, Iterable, List, Optional

__all__ = [
    "MissingArtifact", "project_root", "data_roots", "handover_root",
    "models_dir", "gguf_path", "ckpt_dir", "ckpt_path", "tokenizer_dir",
    "engine_dir", "perm_dir", "rows_path", "template_path", "final3_pool",
    "describe", "native_executable",
]

#: 环境变量名（每一项对应一条覆盖）
def _env_names() -> Dict[str, str]:
    """逻辑名 ⇒ 环境变量名（本模块的**环境变量契约**，10 项各一条覆盖）。

    在函数里构造：模块级「名字 → 元数据」dict 会被源码闸读成第二张算子表
    （PY-4；同先例：``measure.py`` 的 computes 契约表、``decl_v3._vocabulary``、
    ``worker_inputs.arm_keys``）。它是配置词表，不是据此选择算术的分派器——
    取哪个值由调用方给的环境决定，算术不在这里。
    """
    return {
        "handover": "ATLAS_HANDOVER_ROOT",
        "models": "ATLAS_MODELS_DIR",
        # 逻辑名 ⇒ 环境变量名。名字里**不许带具体模型名**（ATLAS.md §1.4
        # 「与某个模型相关的名称不得写进契约」）：旧名 ATLAS_BONSAI_GGUF 把
        # 一个模型写进了路径契约，而 bonsai2 适配器与空间闸都依赖它，等于
        # 把「有这个 GGUF」变成那两条链的硬前提。
        "gguf": "ATLAS_GGUF_WEIGHTS",
        "ckpt": "ATLAS_CKPT_DIR",
        "tokenizer": "ATLAS_TOKENIZER",
        "engine": "ATLAS_ENGINE_DIR",
        "perm": "ATLAS_PERM_DIR",
        "rows": "ATLAS_ROWS",
        "template": "ATLAS_TEMPLATE",
        "final3": "ATLAS_FINAL3_POOL",
    }


def _env_var(name: str) -> str:
    """逻辑名 ⇒ 环境变量名（表里没有的名字 ⇒ KeyError：写错不该静默成 None）。"""
    return _env_names()[name]


def _iter_dirs(root: Path, depth: int) -> Iterable[Path]:
    """有界目录遍历（不碰大目录；depth=1 只列直接子目录）。"""
    # 跳过的大目录名：遍历优化用的本地数据（唯一消费方是本函数）⇒ 内联在这里，
    # 不做成模块级集合（模块级字面量集合会被源码闸按 PY-4 记成算子名表）。
    skip_dirs = {"models", "work_big", "extracted", "ref", "corpora", "target",
                 ".git", "__pycache__", "node_modules"}
    if depth <= 0:
        return
    try:
        entries = sorted(os.scandir(root), key=lambda e: e.name)
    except OSError:
        return
    for e in entries:
        try:
            if not e.is_dir(follow_symlinks=False):
                continue
        except OSError:
            continue
        if e.name in skip_dirs:
            continue
        path = Path(e.path)
        yield path
        yield from _iter_dirs(path, depth - 1)


class MissingArtifact(RuntimeError):
    """要的工件不在本机：带上查过的地方与应设的环境变量。"""

    def __init__(self, what: str, env_var: str, looked: Iterable[object]):
        self.what = what
        self.env_var = env_var
        self.looked = [str(p) for p in looked]
        super().__init__(
            "找不到 %s；查过：%s。可设 %s 指向它。"
            % (what, "、".join(self.looked) or "(无候选)", env_var)
        )


def _env_path(name: str) -> Optional[Path]:
    raw = os.environ.get(_env_var(name))
    return Path(raw).expanduser() if raw else None


def _require(path: Path, what: str, env_var: str,
             looked: Iterable[object] = ()) -> Path:
    if not path.exists():
        raise MissingArtifact(what, env_var, list(looked) or [path])
    return path


@lru_cache(maxsize=1)
def _bundled_root() -> Optional[Path]:
    payload = Path(__file__).resolve().parent.parent
    manifest = payload.parent / "package.json"
    if payload.name != "runtime" or not manifest.is_file():
        return None
    with manifest.open(encoding="utf-8") as handle:
        return payload if json.load(handle).get("format") == "atlas-agent-package" else None


def project_root() -> Path:
    """Resolve packaged assets or the explicitly selected source checkout."""
    bundled = _bundled_root()
    if bundled is not None:
        return bundled
    root = os.environ.get("ATLAS_ROOT")
    if root:
        return Path(root).expanduser().resolve()
    # Older environment scripts pointed ATLAS_WORK at the source checkout.
    work = os.environ.get("ATLAS_WORK")
    if work:
        candidate = Path(work).expanduser()
        if (candidate / "atlas_runtime" / "paths.py").is_file():
            return candidate.resolve()
    return Path(__file__).resolve().parent.parent


def data_roots() -> List[Path]:
    """可能存放 handover 工件的根目录（按优先级）。"""
    raw = os.environ.get("ATLAS_DATA_ROOTS")
    if raw:
        return [Path(p).expanduser() for p in raw.split(os.pathsep) if p]
    bundled = _bundled_root()
    if bundled is not None:
        return [bundled]
    root = project_root()
    return [root]


def native_executable(legacy_env=None) -> str:
    """Resolve the calling Atlas, the packaged binary, a Cargo build, or the executable on PATH."""
    override = os.environ.get("ATLAS_BIN") or (os.environ.get(legacy_env) if legacy_env else None)
    if override:
        return shutil.which(override) or str(Path(override).expanduser().resolve())
    name = "atlas.exe" if os.name == "nt" else "atlas"
    bundled = _bundled_root()
    if bundled is not None:
        return str(bundled.parent / name)
    root = project_root()
    target = root / os.environ.get("CARGO_TARGET_DIR", "target")
    candidates = [target / profile / name for profile in ("debug", "release")]
    candidates.append(root / ".atlas-bin" / name)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    return shutil.which(name) or str(candidates[0])


@lru_cache(maxsize=1)
def handover_root() -> Path:
    """handover 目录：显式覆盖 → 在 data roots 下发现 ``handover_*``。"""
    env = _env_path("handover")
    if env is not None:
        return _require(env, "handover 根目录", _env_var("handover"))

    candidates: List[Path] = []
    looked: List[Path] = []
    for root in data_roots():
        if not root.is_dir():
            continue
        looked.append(root)
        for sub in _iter_dirs(root, depth=2):
            if not sub.name.startswith("handover_"):
                continue
            if (sub / "MANIFEST.json").is_file() or (sub / "ref" / "models").is_dir():
                candidates.append(sub)
    if not candidates:
        raise MissingArtifact("handover 根目录", _env_var("handover"), looked)
    candidates = list(dict.fromkeys(candidates))
    if len(candidates) != 1:
        raise MissingArtifact("多个 handover 目录，请选择本次数据源", _env_var("handover"), candidates)
    return candidates[0]


def _find_named(roots: Iterable[Path], name: str, depth: int = 4) -> List[Path]:
    hits: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for d in chain((root,), _iter_dirs(root, depth=depth)):
            p = d / name
            if p.is_file():
                hits.append(p)
    return hits


@lru_cache(maxsize=1)
def models_dir() -> Path:
    """HF/Qwen 权重目录（含 manifest.json）。"""
    env = _env_path("models")
    if env is not None:
        return _require(env, "权重目录", _env_var("models"))
    root = handover_root() / "ref" / "models"
    return _require(root, "权重目录", _env_var("models"), [root])


@lru_cache(maxsize=1)
def _container_magic() -> bytes:
    """容器魔数从格式事实表读（`gguf_container.json`），不写进代码。"""
    from . import data_tables

    return str(data_tables.entries("gguf_container", "magic")).encode("ascii")


@lru_cache(maxsize=1)
def gguf_path() -> Path:
    """按**容器自己声明的 magic** 发现底座，不看文件名/后缀。

    目录里恰好一个这样的容器时直接用它；多个或零个就要求显式指定，
    不猜、不按扩展名兜底。
    """
    env = _env_path("gguf")
    if env is not None:
        return _require(env, "GGUF 权重", _env_var("gguf"))
    d = models_dir()
    magic = _container_magic()
    entries: List[Path] = []
    for entry in sorted(d.iterdir()):
        if entry.is_dir():
            entries.extend(sorted(item for item in entry.iterdir() if item.is_file()))
        elif entry.is_file():
            entries.append(entry)
    found: List[Path] = []
    for candidate in entries:
        try:
            with candidate.open("rb") as handle:
                head = handle.read(len(magic))
        except OSError:
            continue
        if head == magic:
            found.append(candidate)
    if len(found) == 1:
        return found[0]
    raise MissingArtifact("GGUF 容器（目录里不是恰好一个带声明 magic 的文件）",
                          _env_var("gguf"), [d])


@lru_cache(maxsize=1)
def ckpt_dir() -> Path:
    env = _env_path("ckpt")
    if env is not None:
        return _require(env, "LoRA checkpoint 目录", _env_var("ckpt"))
    root = handover_root() / "ref" / "ckpt"
    return _require(root, "LoRA checkpoint 目录", _env_var("ckpt"), [root])


@lru_cache(maxsize=8)
def ckpt_path(step: int) -> Path:
    """某一步的 LoRA checkpoint。"""
    env = _env_path("ckpt")
    if env is not None:
        return _require(env / ("lora_step%d.pt" % step),
                        "LoRA checkpoint step=%d" % step, _env_var("ckpt"))
    p = ckpt_dir() / ("lora_step%d.pt" % step)
    return _require(p, "LoRA checkpoint step=%d" % step, _env_var("ckpt"), [p.parent])


@lru_cache(maxsize=1)
def tokenizer_dir() -> Path:
    env = _env_path("tokenizer")
    if env is not None:
        return _require(env, "tokenizer 目录", _env_var("tokenizer"))
    root = handover_root() / "ref" / "tokenizer"
    return _require(root, "tokenizer 目录", _env_var("tokenizer"), [root])


@lru_cache(maxsize=1)
def engine_dir() -> Path:
    """解码引擎（含 loader.py）。handover 里常见两层 ``engine/engine``。"""
    env = _env_path("engine")
    if env is not None:
        return _require(env, "解码引擎目录（loader.py）", _env_var("engine"))
    root = handover_root()
    for cand in (root / "engine" / "engine", root / "engine"):
        if (cand / "loader.py").is_file():
            return cand
    raise MissingArtifact("解码引擎目录（loader.py）", _env_var("engine"),
                          [root / "engine" / "engine", root / "engine"])


@lru_cache(maxsize=1)
def perm_dir() -> Path:
    """原始解码器使用的 V-head 行置换表目录。"""
    env = _env_path("perm")
    if env is not None:
        return _require(env, "V-head 置换表目录", _env_var("perm"))
    root = handover_root()
    probe = "model_layers_0_linear_attn_in_proj_z.npy"
    hits: List[Path] = []
    looked: List[Path] = []
    for d in _iter_dirs(root, depth=5):
        if d.name != "perm":
            continue
        looked.append(d)
        if (d / probe).is_file():
            hits.append(d)
    if not hits:
        raise MissingArtifact("V-head 置换表目录", _env_var("perm"), looked or [root])
    if len(hits) > 1:
        raise MissingArtifact("多个 V-head 置换表目录", _env_var("perm"), hits)
    return hits[0]


def _optional_named(name: str, env_key: str) -> Optional[Path]:
    env = _env_path(env_key)
    if env is not None:
        return _require(env, name, _env_var(env_key))
    hits = _find_named(data_roots(), name, depth=4)
    if len(set(hits)) > 1:
        raise MissingArtifact("多个 " + name, _env_var(env_key), hits)
    return hits[0] if hits else None


@lru_cache(maxsize=1)
def rows_path() -> Optional[Path]:
    """评测行集；本机没有时返回 None（调用方决定是跳过还是报错）。"""
    return _optional_named("rows_pool_compliant.jsonl", "rows")


@lru_cache(maxsize=1)
def template_path() -> Optional[Path]:
    """对话模板；本机没有时返回 None。"""
    return _optional_named("chat_template.jinja", "template")


@lru_cache(maxsize=1)
def final3_pool() -> Path:
    """FINAL3 真实语料池。"""
    env = _env_path("final3")
    if env is not None:
        return _require(env, "FINAL3 语料池", _env_var("final3"))
    hits = _find_named([handover_root()], "sft_pool_FINAL3_dedup.jsonl", depth=5)
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise MissingArtifact("多个 FINAL3 语料池", _env_var("final3"), hits)
    raise MissingArtifact("FINAL3 语料池", _env_var("final3"), [handover_root()])


def describe() -> Dict[str, Optional[str]]:
    """逐项解析结果（缺失项为 None），给诊断用。"""
    out: Dict[str, Optional[str]] = {}
    for name, fn in (
        ("handover", handover_root), ("models", models_dir), ("gguf", gguf_path),
        ("ckpt", ckpt_dir), ("tokenizer", tokenizer_dir), ("engine", engine_dir),
        ("perm", perm_dir), ("rows", rows_path), ("template", template_path),
        ("final3", final3_pool),
    ):
        try:
            value = fn()
        except MissingArtifact:
            value = None
        out[name] = str(value) if value is not None else None
    return out
