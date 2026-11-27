"""atlas_runtime.model_declaration -- 模型自报架构声明（atlas.model.declaration/1）

声明只从三处取事实：
  1. 模型 ``config.json``（层数、头数、宽度、词表、位置数）；
  2. 由 config 公式算出的模块形状与参数量（不抄权重、不写死数字）；
  3. Atlas 回执里能逐项定位的测量（每条都带 receipt 与 locator）。

输出是声明层：派生的 L2 量由 ``atlas_runtime.ir_guard`` 程序化生成 computation 文档、
经 ``atlas ir derive`` 求值；没有按某个模型写死的架构展示脚本。
本模块不依赖 torch，也不猜任何测量值；回执与 config 的 weight_hash 不一致时直接失败。

定位：**下游适配器**（Archify 输入），不是 Atlas 核心能力。**生成器**
``build_declaration`` 的参数公式属于 GPT-2 家族，只处理该家族的 config；其它架构
应由模型侧提供自己的声明。**校验闸** ``validate_declaration`` 与家族无关：它只按声明
自己的字段核对结构 —— main 通路是单链、端点即声明的入口/出口组件、``stage`` 分组连续
且全覆盖、中段重复块的组件数与 ``meta.config`` 的层数一致；取不到的事实一律具名报错，
不猜、不用默认值、不认某个架构的形状。

调用形态（所有输入必须显式给出；仓库内不保存具体模型路径或实验结论）：
    ``main(ModelDeclarationArgs(config=…, model_id=…, weight_hash=…,
                                impact=…, tokenview=…, out=…))``
    —— 由 IR 生产者的调用方（前端脚本 / 人工）传入，本模块自己不起进程。

**本模块是 IR 生产者**（设计 §3.1 / §3.2 PY-8）：把模型或已有产物转成 IR / 展示文档，位置在核心之外、与人类用户同级 —— 只能通过写 IR、调用 ``atlas`` 与 Atlas 交互；生产者自己不持有第二入口：不解析 argv、没有 argparse。
调用形态：``main(ModelDeclarationArgs(...)) -> int``。
"""
from __future__ import annotations
from . import data_tables

import hashlib
import json
import os
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from .contract.generated import artifact_id

SCHEMA = artifact_id("model.declaration", 1)

# Family-specific source keys are normalized into the declaration's canonical config.
# 家族表与映射都是数据（`model_family_layouts.json`）；未知家族按各家族用过的键的并集解析。
_FAMILY_TABLE = "model_family_layouts"


def _config_key_maps() -> Dict[str, Dict[str, Any]]:
    families = data_tables.entries(_FAMILY_TABLE, "families")
    return {str(name): dict(spec.get("config_keys") or {})
            for name, spec in families.items()}


def _config_fields() -> Tuple[str, ...]:
    return tuple(data_tables.names(_FAMILY_TABLE, "canonical_fields"))


def _alias_keys(canonical: str) -> List[str]:
    """未知家族的候选源键 = **各已知家族映射里该 canonical 字段实际用过的键**（去重，按家族表序）。

    不另写别名表：别名并集从家族表推导——数据只有一份（家族映射），
    新增家族是加一条 map 条目、别名覆盖面随之扩展；另写一张键名单既是 PY-4 的
    第二张算子表，也会把一批 config 键名字面量带进源码（PY-5 的新违例源）。
    顺序确定（家族表插入序）⇒ 同一 config 的解析结果可复现。
    """
    keys: List[str] = []
    for source_keys in _config_key_maps().values():
        mapped = source_keys.get(canonical)
        aliases = [mapped] if isinstance(mapped, str) else list(mapped or ())
        for key in aliases:
            if key and key not in keys:
                keys.append(key)
    return keys


def _resolve_config(cfg: Dict[str, Any],
                    family_keys: Optional[Dict[str, Any]]) -> Tuple[Dict[str, int], List[str]]:
    """解析 canonical 五字段 ⇒ (取值, 缺失报告)。

    候选键序：**已知家族用其映射**（家族表，行为与家族化之前一致）；
    **未知家族走别名并集**（``_alias_keys``：各家族用过的源键）——不按家族闸门
    硬拒，而是逐字段报告「试过哪些源键、哪个也没取到」。取不到一律进缺失报告，
    不猜、不套默认。
    """
    values: Dict[str, int] = {}
    missing: List[str] = []
    for canonical in _config_fields():
        candidates: List[str] = []
        mapped = (family_keys or {}).get(canonical)
        if mapped:
            candidates.extend([mapped] if isinstance(mapped, str) else [str(k) for k in mapped])
        if not family_keys:                       # 未知家族：家族映射缺席才走别名并集
            for alias in _alias_keys(canonical):
                if alias not in candidates:
                    candidates.append(alias)
        value: Optional[int] = None
        for key in candidates:
            candidate = cfg.get(key)
            if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate > 0:
                value = candidate
                break
        if value is None:
            missing.append("%s（试过 %s）" % (canonical, "/".join(candidates) or "无候选键"))
        else:
            values[canonical] = value
    return values, missing


def _require_config(cfg: Dict[str, Any]) -> Dict[str, int]:
    """config ⇒ canonical 五字段（家族映射 + 未知家族别名解析）。

    未知家族不再以「不支持的家族」拒绝进入：按别名并集逐字段解析，取不全才
    具名报错——报错点名每个缺的 canonical 字段与试过的源键，调用方据此补齐，
    而不是收到一句「你的家族我不认识」。
    """
    family = cfg.get("model_type")
    family_keys = _config_key_maps().get(family) if isinstance(family, str) else None
    values, missing = _resolve_config(cfg, family_keys)
    if missing:
        raise ValueError(
            "config（model_type=%r）缺少正整数键: %s。已知家族走各自映射；未知家族已按"
            "别名并集（各家族映射用过的源键）尝试——仍缺的键请由模型侧声明补齐，"
            "或在 model_family_layouts.json 的 families 里补该家族" % (family, ", ".join(missing)))
    if values["n_embd"] % values["n_head"] != 0:
        raise ValueError("n_embd=%d 不能被 n_head=%d 整除" % (values["n_embd"], values["n_head"]))
    return values


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path, root: Path) -> str:
    return os.path.relpath(str(path.resolve()), str(root.resolve())).replace(os.sep, "/")


def _require_canonical_config(cfg: Any) -> Dict[str, int]:
    if not isinstance(cfg, dict) or not cfg:
        raise ValueError("meta.config 缺失或为空 ⇒ 声明没有可核对的 config 事实（层数无从取得）")
    values: Dict[str, int] = {}
    for key in _config_fields():
        value = cfg.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError("canonical config 缺少正整数 %r：%r" % (key, value))
        values[key] = value
    if values["n_embd"] % values["n_head"] != 0:
        raise ValueError("n_embd=%d 不能被 n_head=%d 整除" % (values["n_embd"], values["n_head"]))
    return values


def parameter_formulas(cfg: Dict[str, int]) -> Dict[str, str]:
    """每条公式只出现 config 键名，便于复核参数量不是抄来的。

    公式是数据（`model_family_layouts.json` 的 `layouts[*].parameter_formulas`），
    Python 不维护第二份 GPT-2 公式串。
    """
    families = data_tables.entries("model_family_layouts", "families")
    layout_name = str(families["gpt2"]["layout"])
    layout = data_tables.entries("model_family_layouts", "layouts")[layout_name]
    return {str(item["key"]): str(item["formula"]) for item in layout["parameter_formulas"]}

def component_param_counts(cfg: Dict[str, int]) -> Dict[str, int]:
    e = cfg["n_embd"]
    head = e // cfg["n_head"]
    ln = 2 * e
    c_attn = e * (3 * e) + 3 * e
    c_proj_attn = e * e + e
    head_params = 3 * (e * head + head)
    c_fc = e * (4 * e) + 4 * e
    c_proj_mlp = (4 * e) * e + e
    block = ln + c_attn + c_proj_attn + ln + c_fc + c_proj_mlp
    return {
        "wte": cfg["vocab_size"] * e,
        "wpe": cfg["n_positions"] * e,
        "ln": ln,
        "c_attn": c_attn,
        "c_proj_attn": c_proj_attn,
        "head": head_params,
        "c_fc": c_fc,
        "c_proj_mlp": c_proj_mlp,
        "block": block,
        "attn_total": c_attn + c_proj_attn,
        "mlp_total": c_fc + c_proj_mlp,
        "total": cfg["vocab_size"] * e + cfg["n_positions"] * e
        + cfg["n_layer"] * block + ln,
    }


def _component(
    cid: str,
    module: str,
    role: str,
    stage: str,
    shape: List[int],
    params: int,
    **extra: Any,
) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": cid,
        "module": module,
        "role": role,
        "stage": stage,
        "shape": shape,
        "params": params,
    }
    item.update(extra)
    return item


def _load_impact(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("缺少 Atlas impact 回执：%s" % path)
    return _read_json(path)


def _load_tokenview(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("缺少 Atlas tokenview 回执：%s" % path)
    return _read_json(path)


def collect_measurements(
    repo_root: Path,
    impact: Dict[str, Any],
    tokenview: Dict[str, Any],
    impact_path: Path,
    tokenview_path: Path,
) -> List[Dict[str, Any]]:
    """只搬运回执中能按 locator 复查的值，不做任何再计算。"""
    records = {r["id"]: r for r in impact.get("records") or []}
    measurements: List[Dict[str, Any]] = []

    for head in (0, 1):
        rid = "real.L0.head%d" % head
        if rid not in records:
            continue
        rec = records[rid]
        measurements.append({
            "id": "ablate.block0.head%d" % head,
            "metric": "delta_loss",
            "unit": "nats",
            "value": rec["delta_loss"],
            "q": rec["q"],
            "n_pairs": rec["n_pairs"],
            "target": "block.0.attn.head.%d" % head,
            "receipt": _rel(impact_path, repo_root),
            "locator": "records[id=%s].delta_loss" % rid,
            "definition": "zero ablation of c_proj input slice [%d:%d)" % (64 * head, 64 * head + 64),
        })

    ood = impact.get("ood_check") or {}
    if "ratio_mean" in ood:
        measurements.append({
            "id": "ood.block0.attn.c_proj",
            "metric": "output_norm_ratio_zero_ablate",
            "unit": "ratio",
            "value": ood["ratio_mean"],
            "target": "block.0.attn.c_proj",
            "receipt": _rel(impact_path, repo_root),
            "locator": "ood_check.ratio_mean",
            "definition": "c_proj output norm after zero ablation / baseline output norm",
        })

    baseline = impact.get("baseline") or {}
    if "loss_mean" in baseline:
        measurements.append({
            "id": "baseline.loss_mean",
            "metric": "loss.mean",
            "unit": "nats",
            "value": baseline["loss_mean"],
            "target": "model",
            "receipt": _rel(impact_path, repo_root),
            "locator": "baseline.loss_mean",
            "definition": "batch-mean teacher-forcing loss of unmodified weights",
        })

    lens = (tokenview.get("logit_lens") or {})
    depths = lens.get("depths") or []
    agreement = lens.get("agreement") or []
    for depth, value in zip(depths, agreement):
        if depth < 1:
            continue
        measurements.append({
            "id": "logit_lens.block%d" % (depth - 1),
            "metric": "logit_lens.agreement",
            "unit": "fraction",
            "value": value,
            "depth": depth,
            "target": "block.%d" % (depth - 1),
            "receipt": _rel(tokenview_path, repo_root),
            "locator": "logit_lens.agreement[%d]" % depth,
            "definition": "top-1 agreement with final logits after ln_f + lm_head projection",
        })

    if "first_depth_ge_0.5" in lens:
        measurements.append({
            "id": "logit_lens.first_depth_ge_0.5",
            "metric": "logit_lens.first_depth_ge_0.5",
            "unit": "depth",
            "value": lens["first_depth_ge_0.5"],
            "target": "model",
            "receipt": _rel(tokenview_path, repo_root),
            "locator": "logit_lens.first_depth_ge_0.5",
        })

    ids = [m["id"] for m in measurements]
    if len(ids) != len(set(ids)):
        raise ValueError("measurement id 重复")
    return measurements


def build_declaration(
    cfg: Dict[str, Any],
    config_path: Path,
    repo_root: Path,
    model_id: str,
    expected_weight_hash: str,
    impact: Dict[str, Any],
    tokenview: Dict[str, Any],
    impact_path: Path,
    tokenview_path: Path,
) -> Dict[str, Any]:
    conf = _require_config(cfg)
    e = conf["n_embd"]
    head_dim = e // conf["n_head"]
    counts = component_param_counts(conf)

    impact_hash = (impact.get("model") or {}).get("weight_hash")
    token_hash = (tokenview.get("model") or {}).get("weight_hash")
    for name, value in (("impact", impact_hash), ("tokenview", token_hash)):
        if value != expected_weight_hash:
            raise ValueError("%s 的 weight_hash=%r，与声明口径 %r 不一致"
                             % (name, value, expected_weight_hash))

    measurements = collect_measurements(
        repo_root, impact, tokenview, impact_path, tokenview_path
    )
    by_id = {m["id"]: m for m in measurements}
    components: List[Dict[str, Any]] = []

    components.append(_component(
        "emb.wte", "transformer.wte", "embedding", "embedding",
        [conf["vocab_size"], e], counts["wte"],
        table="token", dtype="weight",
    ))
    components.append(_component(
        "emb.wpe", "transformer.wpe", "embedding", "embedding",
        [conf["n_positions"], e], counts["wpe"],
        table="position", dtype="weight",
    ))

    for layer in range(conf["n_layer"]):
        prefix = "transformer.h.%d" % layer
        block_id = "block.%d" % layer
        block_measure = ("logit_lens.block%d" % layer) if ("logit_lens.block%d" % layer) in by_id else None
        components.append(_component(
            block_id, prefix, "transformer_block", "block",
            [conf["n_positions"], e], counts["block"],
            block_index=layer, params_aggregate=True,
            measurements=[block_measure] if block_measure else [],
        ))
        components.append(_component(
            block_id + ".ln1", prefix + ".ln_1", "layer_norm", "block.detail",
            [e], counts["ln"], norm="LayerNorm", eps=cfg.get("layer_norm_epsilon"),
        ))
        components.append(_component(
            block_id + ".attn", prefix + ".attn", "attention", "block.detail",
            [conf["n_positions"], e], counts["attn_total"],
            num_heads=conf["n_head"], params_aggregate=True,
        ))
        components.append(_component(
            block_id + ".attn.c_proj", prefix + ".attn.c_proj",
            "attention_output_projection", "block.detail",
            [e, e], counts["c_proj_attn"],
            params_included_in=block_id + ".attn",
        ))
        components.append(_component(
            block_id + ".ln2", prefix + ".ln_2", "layer_norm", "block.detail",
            [e], counts["ln"], norm="LayerNorm", eps=cfg.get("layer_norm_epsilon"),
        ))
        components.append(_component(
            block_id + ".mlp", prefix + ".mlp", "mlp", "block.detail",
            [conf["n_positions"], e], counts["mlp_total"],
            expansion=4 * e, params_aggregate=True,
        ))
        components.append(_component(
            block_id + ".mlp.fc", prefix + ".mlp.c_fc", "mlp_fc", "block.detail",
            [e, 4 * e], counts["c_fc"],
        ))
        components.append(_component(
            block_id + ".mlp.proj", prefix + ".mlp.c_proj", "mlp_proj", "block.detail",
            [4 * e, e], counts["c_proj_mlp"],
        ))

    for head in range(conf["n_head"]):
        refs: List[str] = []
        candidate = "ablate.block0.head%d" % head
        if head in (0, 1) and candidate in by_id:
            refs = [candidate]
        components.append(_component(
            "block.0.attn.head.%d" % head, "transformer.h.0.attn",
            "attention_head", "block.0.detail",
            [e, 3 * head_dim], counts["head"],
            head_index=head,
            query_slice=[head * head_dim, (head + 1) * head_dim],
            key_slice=[e + head * head_dim, e + (head + 1) * head_dim],
            value_slice=[2 * e + head * head_dim, 2 * e + (head + 1) * head_dim],
            output_slice=[head * head_dim, (head + 1) * head_dim],
            params_included_in="block.0.attn",
            measurement_definition="c_proj input slice [%d:%d)"
            % (head * head_dim, (head + 1) * head_dim),
            measurements=refs,
        ))

    ood_ref = ["ood.block0.attn.c_proj"] if "ood.block0.attn.c_proj" in by_id else []
    for comp in components:
        if comp["id"] == "block.0.attn.c_proj":
            comp["measurements"] = ood_ref

    components.append(_component(
        "block.0.add1", "transformer.h.0", "residual_add", "block.0.detail",
        [conf["n_positions"], e], 0, op="residual_add", inputs=["block.0", "block.0.attn.c_proj"],
    ))
    components.append(_component(
        "block.0.add2", "transformer.h.0", "residual_add", "block.0.detail",
        [conf["n_positions"], e], 0, op="residual_add", inputs=["block.0.add1", "block.0.mlp.proj"],
    ))

    components.append(_component(
        "ln_f", "transformer.ln_f", "final_layer_norm", "output",
        [e], counts["ln"], norm="LayerNorm", eps=cfg.get("layer_norm_epsilon"),
    ))
    components.append(_component(
        "lm_head", "lm_head", "lm_head", "output",
        [e, conf["vocab_size"]], 0, tied_to="emb.wte", dtype="weight",
    ))

    flow: List[Dict[str, Any]] = []

    def edge(eid: str, src: str, dst: str, label: str, scope: str = "main",
             residual: bool = False) -> None:
        flow.append({
            "id": eid, "from": src, "to": dst, "label": label,
            "scope": scope, "residual": residual,
        })

    edge("main.emb.wte-block0", "emb.wte", "block.0", "token embedding")
    edge("main.emb.wpe-block0", "emb.wpe", "block.0", "position embedding")
    for layer in range(conf["n_layer"] - 1):
        edge("main.block%d-block%d" % (layer, layer + 1),
             "block.%d" % layer, "block.%d" % (layer + 1), "hidden state")
    edge("main.block%d-ln_f" % (conf["n_layer"] - 1),
         "block.%d" % (conf["n_layer"] - 1), "ln_f", "final hidden state")
    edge("main.ln_f-lm_head", "ln_f", "lm_head", "normalized hidden state")

    scope = "block.0.detail"
    edge("detail.block0-ln1", "block.0", "block.0.ln1", "residual stream", scope)
    edge("detail.ln1-attn", "block.0.ln1", "block.0.attn", "normalized hidden", scope)
    for head in range(conf["n_head"]):
        edge("detail.attn-head%d" % head, "block.0.attn",
             "block.0.attn.head.%d" % head, "Q/K/V slice %d" % head, scope)
    for head in range(conf["n_head"]):
        edge("detail.head%d-cproj" % head, "block.0.attn.head.%d" % head,
             "block.0.attn.c_proj", "head output %d" % head, scope)
    edge("detail.cproj-add1", "block.0.attn.c_proj", "block.0.add1", "attention output", scope)
    edge("detail.add1-ln2", "block.0.add1", "block.0.ln2", "residual stream", scope)
    edge("detail.ln2-mlp_fc", "block.0.ln2", "block.0.mlp.fc", "normalized hidden", scope)
    edge("detail.mlp_fc-mlp_proj", "block.0.mlp.fc", "block.0.mlp.proj", "GELU(·)", scope)
    edge("detail.mlp_proj-add2", "block.0.mlp.proj", "block.0.add2", "MLP output", scope)
    edge("detail.residual-block0-add1", "block.0", "block.0.add1", "residual bypass", scope, True)
    edge("detail.residual-block0-add2", "block.0", "block.0.add2", "residual bypass", scope, True)
    edge("detail.add2-block1", "block.0.add2", "block.1", "block output", scope)

    config_rel = _rel(config_path, repo_root)
    receipts = [
        {
            "path": _rel(impact_path, repo_root),
            "schema": impact.get("schema"),
            "sha256": _sha256(impact_path),
            "used_for": ["head ablation", "c_proj OOD norm", "baseline loss"],
        },
        {
            "path": _rel(tokenview_path, repo_root),
            "schema": tokenview.get("schema"),
            "sha256": _sha256(tokenview_path),
            "used_for": ["per-depth logit-lens agreement"],
        },
    ]

    declaration = {
        "schema": SCHEMA,
        "meta": {
            "model_id": model_id,
            "weight_hash": expected_weight_hash,
            "family": cfg.get("model_type"),
            "architecture": (cfg.get("architectures") or [None])[0],
            "config": conf,
            "config_path": config_rel,
        },
        "components": components,
        "flow": flow,
        "evidence": {
            "weight_hash": expected_weight_hash,
            "weight_hash_source": _rel(impact_path, repo_root) + "#model.weight_hash",
            "config_path": config_rel,
            "config_sha256": _sha256(config_path),
            "receipts": receipts,
            "parameter_total": counts["total"],
            "parameter_formulas": parameter_formulas(conf),
            "measurement_count": len(measurements),
            "measurements": measurements,
        },
    }
    validate_declaration(declaration)
    return declaration


def config_layer_count(cfg: Any) -> int:
    """Read the canonical layer-count fact carried by a declaration."""
    values = _require_canonical_config(cfg)
    return values["n_layer"]


def _main_backbone(main: List[Dict[str, Any]]) -> Tuple[List[str], List[str], str]:
    """把 ``scope == "main"`` 的边归约为一条主干，返回 ``(路径, 入口组件, 出口组件)``。

    要求（全部只依赖边本身，不看 id 长相、不看角色名）：
      * 每个组件在主干上至多一个后继（分支要写进自己的 scope）；
      * 至多一处汇入：入口侧的若干个源组件汇进同一个后继；
      * 出口组件唯一；从入口出发必须走到全部 main 节点（无环路、无孤立支路）；
      * 没有重复边、没有自环。
    """
    succ: Dict[str, str] = {}
    pred_count: Dict[str, int] = {}
    order: List[str] = []
    pairs: set = set()

    def note(node: str) -> None:
        if node not in order:
            order.append(node)

    for item in main:
        src, dst = item["from"], item["to"]
        if src == dst:
            raise ValueError("flow %s 在 main 上自环：%s" % (item.get("id"), src))
        if (src, dst) in pairs:
            raise ValueError("main flow 有重复边：%s → %s" % (src, dst))
        pairs.add((src, dst))
        if src in succ:
            raise ValueError("component %s 在 main flow 上有多个后继（已有 %s，又来 %s）"
                             " ⇒ 主干必须是单链，分支请声明在自己的 scope 里"
                             % (src, succ[src], dst))
        succ[src] = dst
        pred_count[dst] = pred_count.setdefault(dst, 0) + 1
        note(src)
        note(dst)

    nodes = set(order)
    # 入度未登记 == 没有入边；不用「缺了就当 0」的读法，直接写成存在性判断（PY-6）。
    sources = [n for n in order if n not in pred_count or pred_count[n] == 0]
    if not sources:
        raise ValueError("main flow 里每个组件都有入边 ⇒ 主干成环，没有入口：%s"
                         % ", ".join(sorted(nodes)))
    sinks = [n for n in order if n not in succ]
    if len(sinks) != 1:
        raise ValueError("main flow 的出口组件必须唯一，实际有 %d 个：%s"
                         % (len(sinks), ", ".join(sorted(sinks)) or "无"))
    sink = sinks[0]

    prefix: List[str] = []
    if len(sources) == 1:
        head = sources[0]
    else:
        dead = sorted(s for s in sources if s not in succ)
        if dead:
            raise ValueError("入口组件 %s 在 main flow 上没有后继 ⇒ 没有汇入主干"
                             % ", ".join(dead))
        heads = sorted({succ[s] for s in sources})
        if len(heads) != 1:
            raise ValueError("main flow 的入口组件 %s 汇入了不同组件 %s ⇒ 入口处分叉"
                             % (", ".join(sorted(sources)), ", ".join(heads)))
        head = heads[0]
        if pred_count[head] != len(sources):
            raise ValueError("component %s 除入口组件 %s 外还有其它入边"
                             " ⇒ 汇入只允许发生在主干入口（中段汇合使主干不再是单链）"
                             % (head, ", ".join(sorted(sources))))
        prefix = list(sources)

    path: List[str] = []
    walked: set = set()
    cur = head
    while True:
        if cur in walked:
            raise ValueError("main flow 从 %s 起成环：回到已走过的 component %s" % (head, cur))
        walked.add(cur)
        path.append(cur)
        if cur not in succ:
            break
        nxt = succ[cur]
        if nxt != head and pred_count[nxt] != 1:
            raise ValueError("component %s 在 main flow 上有 %d 条入边 ⇒ 主干在中段汇合"
                             % (nxt, pred_count[nxt]))
        cur = nxt
    unreachable = sorted(nodes - walked - set(prefix))
    if unreachable:
        raise ValueError("main flow 里有从入口 %s 走不到的 component：%s ⇒ 环路或孤立支路"
                         % (head, ", ".join(unreachable)))
    return prefix + path, sources, sink


def _check_main_flow(doc: Dict[str, Any]) -> None:
    """主干的**结构**不变量：连通单链、端点即声明的入口/出口、stage 全覆盖且连续、
    重复块的组件数来自声明并与 config 层数核对。不出现任何架构名、id 字面量或固定深度。
    """
    main = [e for e in doc["flow"] if e["scope"] == "main"]
    if not main:
        raise ValueError("声明没有任何 scope='main' 的 flow 边 ⇒ 主干通路无从核对")
    components = doc["components"]
    comp_by_id = {c["id"]: c for c in components}
    path, sources, sink = _main_backbone(main)

    stage_of = {cid: comp_by_id[cid]["stage"] for cid in path}
    on_path = set(path)
    # (a) 覆盖：主干上出现过的 stage，其全部组件都必须在主干上
    main_stages = set(stage_of.values())
    for item in components:
        if item["stage"] in main_stages and item["id"] not in on_path:
            raise ValueError("component %s 声明 stage=%r，而同 stage 的组件都在 main flow 上，"
                             "它没有接入主干 ⇒ 孤立组件" % (item["id"], item["stage"]))
    # stage 不得被拆成多段（同一 stage 的组件在主干上必须连续出现）
    positions: Dict[str, List[int]] = {}
    for i, cid in enumerate(path):
        positions.setdefault(stage_of[cid], []).append(i)
    for stage, pos in positions.items():
        if pos != list(range(pos[0], pos[-1] + 1)):
            raise ValueError("stage %r 在 main flow 上被拆成多段（位置 %s，组件 %s）"
                             " ⇒ 同一段重复块必须连续"
                             % (stage, pos, [path[i] for i in pos]))

    # (b) 端点：入口侧就是主干上没有入边的组件，出口侧就是唯一的终点组件
    entry = set(sources)
    exit_stage = stage_of[sink]
    # (c) 中段重复块 = 主干上去掉入口组件与出口 stage 之后剩下的组件；
    #     谁是重复块由声明的 stage 决定，不靠 id 形状、不靠某个角色字面量。
    blocks = [cid for cid in path if cid not in entry and stage_of[cid] != exit_stage]
    if not blocks:
        raise ValueError("main flow 没有中段重复块：入口组件 %s 之后直接进入出口 stage %r"
                         "（主干 %s）⇒ 声明需要用独立的 stage 标出重复块，层数才可能核对"
                         % (", ".join(sorted(entry)), exit_stage, " → ".join(path)))
    declared = config_layer_count(doc.get("meta", {}).get("config"))
    if len(blocks) != declared:
        raise ValueError("声明的重复块组件数 %d（%s）与 meta.config['n_layer']=%d 不一致"
                         % (len(blocks), ", ".join(blocks), declared))

    # 同一 (stage, role) 的组件就是同一个重复块的实例：module 不得重复、params 不得互相矛盾
    groups: Dict[Tuple[str, str], List[str]] = {}
    for cid in blocks:
        groups.setdefault((stage_of[cid], comp_by_id[cid]["role"]), []).append(cid)
    for (stage, role), cids in groups.items():
        modules = [comp_by_id[cid]["module"] for cid in cids]
        dup = sorted({m for m in modules if modules.count(m) > 1})
        if dup:
            raise ValueError("stage=%r role=%r 的重复块中有组件指向同一个 module %s（%s）"
                             " ⇒ 同一段在 main flow 上重复出现"
                             % (stage, role, ", ".join(dup), ", ".join(cids)))
        params = {comp_by_id[cid]["params"] for cid in cids}
        if len(params) > 1:
            raise ValueError("stage=%r role=%r 的 %d 个重复块组件 params 不一致（%s）：%s"
                             " ⇒ 同一 (stage, role) 必须是同一个块的实例"
                             % (stage, role, len(cids), sorted(params), ", ".join(cids)))


def validate_declaration(doc: Dict[str, Any]) -> None:
    if doc.get("schema") != SCHEMA:
        raise ValueError("schema 必须是 %s" % SCHEMA)
    ids = [c["id"] for c in doc["components"]]
    if len(ids) != len(set(ids)):
        raise ValueError("component id 重复")
    id_set = set(ids)
    measurement_ids = {m["id"] for m in doc["evidence"]["measurements"]}
    for item in doc["components"]:
        for key in ("id", "module", "role", "stage", "shape", "params"):
            if key not in item:
                raise ValueError("component %s 缺字段 %s" % (item.get("id"), key))
        for ref in item.get("measurements") or []:
            if ref not in measurement_ids:
                raise ValueError("component %s 引用了不存在的测量 %r" % (item["id"], ref))
    for item in doc["flow"]:
        if "scope" not in item:
            raise ValueError("flow %s 缺字段 scope" % item.get("id"))
        if item["from"] not in id_set or item["to"] not in id_set:
            raise ValueError("flow 端点不存在：%r" % item)
    _check_main_flow(doc)


def write_atomic(path: Path, doc: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)



@dataclass(frozen=True)
class ModelDeclarationArgs:
    """生成 ``atlas.model.declaration/1`` 的输入（都是调用方给的证据）。"""
    repo_root: Path
    config: Path
    model_id: str
    weight_hash: str
    impact: Path
    tokenview: Path
    out: Path


def main(a: ModelDeclarationArgs) -> int:

    repo_root = a.repo_root.resolve()
    out_path = a.out if a.out.is_absolute() else repo_root / a.out
    cfg = _read_json(a.config)
    impact = _load_impact(a.impact)
    tokenview = _load_tokenview(a.tokenview)

    doc = build_declaration(
        cfg,
        a.config,
        repo_root,
        a.model_id,
        a.weight_hash,
        impact,
        tokenview,
        a.impact,
        a.tokenview,
    )
    write_atomic(out_path, doc)

    by_role: Dict[str, int] = {}
    for comp in doc["components"]:
        by_role[comp["role"]] = by_role.setdefault(comp["role"], 0) + 1
    print("declaration: %d components, %d flow edges, %d measurements, %d params -> %s"
          % (len(doc["components"]), len(doc["flow"]),
             len(doc["evidence"]["measurements"]), doc["evidence"]["parameter_total"],
             _rel(out_path, repo_root)))
    print("roles: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(by_role.items())))
    return 0
