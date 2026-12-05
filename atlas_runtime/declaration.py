"""atlas_runtime.declaration -- **模型自己声明自己**（L1 声明层）

三件产物，全部从模型对象**自动导出**，不含任何硬编码的架构名：
  1. `manifest`  : 模块树 + 角色表 + 参数量 + config + 能力清单 + 权重哈希
  2. `roles`     : 谁扮演 attention-like / ssm-like / mlp-like / moe-router / moe-expert / ...
  3. `equations` : 按角色展开的**前向方程**（数学被"解明"，不是人写的）

**为什么要角色而不是名字**：换架构（MoE / 别的家族）时，
  探针与判据**一行不改**，只换"本模型里谁扮演哪个角色"。
  ⇒ 角色判定必须靠**结构签名 + 形状 + config**，不能靠名字
  （例：某家族稠密前馈的 `mlp.gate_proj` 是门控，MoE 的 `mlp.gate` 是路由 —— 名字都会撞）。

角色判定优先级（高 → 低）：
  moe-router > moe-expert > ssm-like > attention-like > mlp-like > norm-like > embed-like > lm_head
"""
from __future__ import annotations
from atlas_runtime.py_discipline import recognition
from atlas_runtime.model_identity import sampled_values

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Tuple

from . import data_tables
from .contract.generated import artifact_id

#: 动态 torch 层的类型占位：导入期不拉 torch（PY-10）；真正用到时在函数内导入。
TorchModule = Any

#: 角色优先级 / 专家数键名 / experts 判定正则都是数据（`declaration_roles.json`）。
ROLE_ORDER = data_tables.ref("declaration_roles", "role_order", kind="list")
EXPERT_COUNT_KEYS = data_tables.ref("declaration_roles", "expert_count_keys", kind="list")


def _experts_child_re():
    return re.compile(str(data_tables.entries("declaration_roles", recognition("child_regex_key"))))


def n_experts_of(cfg: Optional[dict]) -> Optional[int]:
    """从 config 里取专家数（认各家族的键名）。取不到 ⇒ None（不猜）。"""
    for k in EXPERT_COUNT_KEYS:
        v = (cfg or {}).get(k)
        try:
            if v:
                return int(v)
        except (TypeError, ValueError):
            continue
    return None

# --------------------------------------------------------------------- 角色签名
def _has(m, *names) -> bool:
    return any(hasattr(m, n) for n in names)


def _sub(m, *names) -> bool:
    from torch import nn as _nn
    return any(isinstance(getattr(m, n, None), _nn.Module) for n in names)


def infer_role(m: TorchModule, cfg: Optional[dict] = None, path: str = "") -> str:
    """按结构签名判定角色。cfg = 模型 config（用于 MoE 路由数等）。

    path = 模块在 named_modules 里的全路径（不含 root），用于判定"是不是 experts 的直接子块"。
    """
    from torch import nn as _nn
    cls = type(m).__name__.lower()
    tail = (path or "").rsplit(".", 1)[-1].lower()
    ne = n_experts_of(cfg)
    # 0) MoE 路由（最可靠的结构判据）：**输出维度 == 专家数** 的小线性层
    #    （各家族的路由层命名不一：gate / router / gating；稠密前馈的 gate_proj
    #      输出维度 = 4*hidden，不会命中）
    outf = getattr(m, "out_features", None)
    if ne and outf == int(ne) and "expert" not in (path or "").lower():
        return "moe-router"
    # 1) MoE 路由：末段名**恰好**是 router/gate（不是 gate_proj —— 那是稠密前馈的一半）
    if tail in data_tables.entries("declaration_roles", "router_tail_names") \
            and not _sub(m, "up_proj", "down_proj", "gate_proj"):
        if ne or "expert" in (path or "").lower():
            return "moe-router"
    # 1b) **融合实现**的专家容器：没有子专家模块，整个 experts 是一块带 3D 权重的容器
    if tail == "experts" and ne:
        return "moe-expert"
    # 2) MoE 专家：**experts 容器的直接子块**（其内部的 mlp 仍判 mlp-like）
    if _experts_child_re().search(path or ""):
        return "moe-expert"
    # 3) 线性注意力 / SSM（Gated DeltaNet）：有 A_log / dt_bias / conv1d / in_proj
    if _has(m, "A_log", "dt_bias") or _sub(m, "conv1d", "in_proj"):
        return "ssm-like"
    # 4) 全注意力：q/k/v/o 四件套（**或**融合投影 c_attn，如 GPT-2 的 Conv1D 家族）
    if _sub(m, "q_proj", "k_proj", "v_proj", "o_proj") or (
            _sub(m, "q_proj", "k_proj", "v_proj") and _sub(m, "o_proj")):
        return "attention-like"
    if _sub(m, "q_k_v_proj"):  # 融合 QKV + 独立输出投影（Spark2_5 系打包）
        return "attention-like"
    if _sub(m, "c_attn"):
        return "attention-like"
    # 5) 前馈：gate/up/down（**或** Conv1D 家族的 c_fc/c_proj）
    if _sub(m, "up_proj", "down_proj") or _sub(m, "gate_proj", "down_proj"):
        return "mlp-like"
    if _sub(m, "c_fc", "c_proj"):
        return "mlp-like"
    # 6) 归一化
    if isinstance(m, (_nn.LayerNorm, _nn.RMSNorm)) or "norm" in cls:
        return "norm-like"
    # 7) 嵌入
    if isinstance(m, _nn.Embedding):
        return "embed-like"
    return "other"


def _has_vocab_width(m: TorchModule, vocab: Optional[int]) -> bool:
    out = getattr(m, "out_features", None)
    weight = getattr(m, "weight", None)
    return bool(vocab and out == vocab and getattr(weight, "ndim", None) == 2)


# --------------------------------------------------------------------- 参数量
def _n_params(m: TorchModule) -> Tuple[int, int]:
    tot = sum(p.numel() for p in m.parameters())
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return tot, tr


def _shape_of(m: TorchModule) -> List[int]:
    for p in m.parameters(recurse=False):
        return list(p.shape)
    for b in m.buffers(recurse=False):
        return list(b.shape)
    return []


# --------------------------------------------------------------------- 前向方程
def _equations_for(m: TorchModule, role: str, name: str) -> Optional[Dict[str, Any]]:
    """按角色展开前向方程（模板/附加字段来自 `declaration_roles.json` 数据）。"""
    spec = (data_tables.entries("declaration_roles", "role_equations") or {}).get(role)
    if not spec:
        return None
    cfgm = getattr(m, "config", None)
    values = {
        "heads": getattr(cfgm, "num_attention_heads", None)
        or getattr(cfgm, "num_key_value_heads", None),
        "hidden": getattr(cfgm, "hidden_size", None),
        "n_experts": n_experts_of({k: getattr(cfgm, k, None) for k in EXPERT_COUNT_KEYS}),
        "vocab": getattr(m, "num_embeddings", None) or getattr(m, "out_features", None),
    }
    expr = str(spec.get("expr") or "")
    probe = spec.get("gate_probe")
    if probe and _sub(m, str(probe)):
        expr = str(spec.get("expr_gated") or expr)
    out: Dict[str, Any] = {"module": name, "role": role, "expr": expr,
                           "params": _n_params(m)[0]}
    for key in spec.get("carry") or ():
        out[str(key)] = values.get(str(key))
    if spec.get("note"):
        out["note"] = str(spec["note"])
    return out

# --------------------------------------------------------------------- 声明
def declare(model: TorchModule, name: str = "", extra: Optional[dict] = None) -> Dict[str, Any]:
    """**模型自声明**：返回 manifest（含角色表、参数量、能力、前向方程、哈希）。"""
    cfg = getattr(model, "config", None)
    cfgd = {}
    if isinstance(cfg, Mapping):
        cfgd = dict(cfg)
    elif cfg is not None:
        try:
            cfgd = json.loads(cfg.to_json())
        except Exception:
            cfgd = {k: v for k, v in vars(cfg).items()
                    if isinstance(v, (int, float, str, bool, float)) or v is None}
    vocab = cfgd.get("vocab_size") or getattr(cfg, "vocab_size", None)
    from .output_head import declared_head, registered_aliases
    head, head_declared = declared_head(model)
    shape_candidates = []

    tree: List[Dict[str, Any]] = []
    roles: Dict[str, List[str]] = {r: [] for r in ROLE_ORDER}
    role_params: Dict[str, int] = {r: 0 for r in ROLE_ORDER}
    eqs: List[Dict[str, Any]] = []
    top = None
    for pname, p in model.named_parameters():
        if p.dim() >= 2:
            top = p
            break

    for mname, m in model.named_modules():
        if mname == "":
            mname = "<root>"
        role = infer_role(m, cfgd, mname)
        is_head = m is head
        if _has_vocab_width(m, vocab):
            shape_candidates.append(mname)
        if is_head and role == "other":
            role = "lm_head"
        tot, tr = _n_params(m)
        if head_declared and is_head and role != "lm_head":
            # A shared module can also serve as the input embedding.
            roles["lm_head"].append(mname)
            role_params["lm_head"] += tot
        tree.append({"name": mname, "class": type(m).__name__, "role": role,
                     "params": tot, "trainable": tr, "shape": _shape_of(m),
                     "children": [c for c, _ in m.named_children()],
                     "dtype": str(next((p.dtype for p in m.parameters(recurse=False)), "n/a"))})
        if role in roles:
            roles[role].append(mname)
            role_params[role] += tot
        e = _equations_for(m, role, mname)
        if e is not None:
            eqs.append(e)

    # 后处理：**直接拥有 moe-router 子模块的容器 = MoE block**（否则它会落进 other）
    role_of = {t["name"]: t["role"] for t in tree}
    for t in tree:
        if t["role"] != "other":
            continue
        for k in t["children"]:
            full = k if t["name"] == "<root>" else "%s.%s" % (t["name"], k)
            if role_of.get(full) == "moe-router":
                t["role"] = "moe-block"
                roles["moe-block"].append(t["name"])
                role_params["moe-block"] += t["params"]
                break

    total, trainable = _n_params(model)
    n_layers = 0
    layer_index_unresolved: List[str] = []
    for r in roles["attention-like"] + roles["ssm-like"]:
        parts = r.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    n_layers = max(n_layers, int(parts[i + 1]) + 1)
                except ValueError:
                    # 层号解析失败不是通过：模块名进 structure.unmapped，
                    # n_layers 只作已归入层的计数，缺口有名字可查。
                    layer_index_unresolved.append(r)

    # 权重哈希（用少量张量的统计，避免整模型读一遍）
    h = hashlib.sha256()
    cnt = 0
    for mname, m in model.named_modules():
        for pn, p in m.named_parameters(recurse=False):
            h.update(pn.encode("utf-8"))
            h.update(str(tuple(p.shape)).encode("utf-8"))
            h.update(sampled_values(p).cpu().numpy().tobytes())
            cnt += 1
            if cnt > 400:
                break
        if cnt > 400:
            break

    # ---- 逐层结构：把角色模块按「父模块」聚成层 ----
    # （与权重路径 structure_to_declaration 的形状一致 ⇒ 空间构建器对任意来源一视同仁）
    layer_blocks: Dict[int, Dict[str, Any]] = {}
    structure_roles = data_tables.entries("declaration_roles", "structure_roles")
    for t in tree:
        if t["role"] not in structure_roles:
            continue
        nm = t["name"]
        if "." not in nm:
            continue
        parent = nm.rsplit(".", 1)[0]
        li = _layer_index(parent)
        if li is None:
            continue
        L = layer_blocks.setdefault(li, {"index": li, "blocks": {}, "params": 0})
        blk = L["blocks"].setdefault(t["role"], {"role": t["role"], "params": 0, "n_tensors": 0})
        blk["params"] += int(t["params"])
        blk["n_tensors"] += 1
        L["params"] += int(t["params"])
    structure = {"layers": [layer_blocks[i] for i in sorted(layer_blocks)]}
    if layer_blocks:
        n_layers = max(layer_blocks) + 1      # **层数按聚出来的层算**（与家族命名无关）
    if layer_index_unresolved:
        # 解析不出层号的名字 = 没归进任何层：按清单的 unmapped 契约列出来，
        # 不静默丢掉；n_unmapped 与列表长度同源。
        unmapped = sorted(set(structure.get("unmapped") or []) | set(layer_index_unresolved))
        structure["unmapped"] = unmapped
        structure["n_unmapped"] = len(unmapped)

    from .nodes.generation import cache_length
    cached_tokens = cache_length(getattr(model, "past_key_values", None))
    manifest = {
        "schema": artifact_id("model_manifest", 1),   # 清单 ≠ 声明（见 weights.py 同一处说明）
        "name": name or type(model).__name__,
        "class": type(model).__name__,
        "created": extra.get("created") if extra else None,
        "config": cfgd,
        "n_params": total, "n_trainable": trainable,
        "n_modules": len(tree), "n_layers": n_layers,
        "roles": {k: v for k, v in roles.items() if v},
        "role_params": {k: v for k, v in role_params.items() if v},
        "capabilities": {
            "supports_kv_cache": True if cached_tokens is not None else None,
            "has_lm_head": True if roles["lm_head"] else (False if head_declared and head is None else None),
            "vocab_size": vocab,
            "dtype": str(top.dtype) if top is not None else "n/a",
            "device": str(next(model.parameters()).device) if total else "n/a",
            "n_experts": n_experts_of(cfgd),
            "is_moe": bool(n_experts_of(cfgd)),
        },
        "structure": structure,
        "output_head": {"source": "get_output_embeddings" if head_declared else "unresolved",
                        "declared_modules": list(roles["lm_head"]), "shape_candidates": shape_candidates,
                        "aliases": {k:v for k,v in registered_aliases(model).items()
                                    if k in roles["lm_head"] or k in shape_candidates}},
        "equations": eqs,
        "tree": tree,
        "weight_hash": h.hexdigest()[:16],
    }
    if extra:
        manifest.update({k: v for k, v in extra.items() if k not in manifest})
    return manifest


def _layer_index(path: str) -> Optional[int]:
    """从模块路径里取层号（'model.layers.3' ⇒ 3；取不到 ⇒ None）。

    规则：**路径里最后一个数字段**就是层号 ⇒ 与家族无关（layers.N / h.N / blocks.N 都行）。
    """
    parts = str(path).split(".")
    for p in reversed(parts):
        if p.isdigit():
            return int(p)
    return None


def upgrade_declaration(old: Dict[str, Any]) -> Dict[str, Any]:
    """旧声明（v1）⇒ **v2**：补齐逐层结构与能力键，**不必重新加载模型**。

    为什么要这一步：v1 的运行期声明没有 `structure.layers` ⇒ 空间构建器只能
    「按角色摊平」重建层块（256 个块，而不是逐层的 192 个）。v1 里留着 `tree`
    （每个模块的名字/角色/参数量）⇒ 逐层结构可以**从 tree 重算**。
    """
    new = dict(old or {})
    new["schema"] = artifact_id("model_manifest", 1)
    tree = new.get("tree") or []
    structure = new.get("structure") or {}
    if not (structure.get("layers") or []):
        layer_blocks: Dict[int, Dict[str, Any]] = {}
        structure_roles = data_tables.entries("declaration_roles", "structure_roles")
        for t in tree:
            if t.get("role") not in structure_roles:
                continue
            nm = str(t.get("name", ""))
            if "." not in nm:
                continue
            li = _layer_index(nm.rsplit(".", 1)[0])
            if li is None:
                continue
            L = layer_blocks.setdefault(li, {"index": li, "blocks": {}, "params": 0,
                                             "params_missing": 0})
            blk = L["blocks"].setdefault(t["role"], {"role": t["role"], "params": 0,
                                                      "n_tensors": 0, "params_missing": 0})
            declared = t.get("params")
            blk["n_tensors"] += 1
            if declared is None:
                # 没声明参数量的张量**不折成 0**：记一条 `params_missing`，
                # 让读清单的人看得见「这个和是下限」，而不是把缺失当成一个真实的零。
                blk["params_missing"] += 1
                L["params_missing"] += 1
            else:
                blk["params"] += int(declared)
                L["params"] += int(declared)
        new["structure"] = {"layers": [layer_blocks[i] for i in sorted(layer_blocks)]}
        if layer_blocks:
            new["n_layers"] = max(layer_blocks) + 1
    caps = dict(new.get("capabilities") or {})
    cfg = new.get("config") or {}
    caps.setdefault("width", cfg.get("hidden_size") or None)
    caps.setdefault("heads", cfg.get("num_attention_heads") or None)
    caps.setdefault("kv_heads", cfg.get("num_key_value_heads") or None)
    caps.setdefault("vocab_size", cfg.get("vocab_size") or None)
    new["capabilities"] = caps
    new.setdefault("equations", [])
    new.setdefault("config", {})
    return new


def role_table(manifest: Dict[str, Any]) -> str:
    """人类可读的角色表（也是"模型数学"的目录）。"""
    out = ["%-14s %-10s %-14s" % ("role", "n_modules", "params"),
           "-" * 42]
    for r in ROLE_ORDER:
        if r in manifest.get("roles", {}):
            out.append("%-14s %-10d %-14d" % (r, len(manifest["roles"][r]),
                                              manifest.get("role_params", {}).get(r, 0)))
    out.append("-" * 42)
    # 参数量没声明就印 `?`（与同一行的 layers / experts 一个待遇），不印一个看起来像数的 0。
    out.append("total params: %s  |  layers: %s  |  experts: %s"
               % (manifest.get("n_params", "?"), manifest.get("n_layers"),
                  manifest.get("capabilities", {}).get("n_experts")))
    return "\n".join(out)


def equation_text(manifest: Dict[str, Any], limit: int = 40) -> str:
    """自动导出的前向方程（按角色去重后的代表式）。"""
    seen, out = set(), []
    for e in manifest.get("equations", []):
        k = (e.get("role"), e.get("expr"))
        if k in seen:
            continue
        seen.add(k)
        out.append("[%-14s] %-58s %s" % (e.get("role"), e.get("expr"), e.get("note", "")))
        if len(out) >= limit:
            break
    return "\n".join(out)
