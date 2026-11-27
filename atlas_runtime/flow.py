# -*- coding: utf-8 -*-
"""atlas_runtime.flow —— **Atlas 计算计划**（atlas.plan/1）的 Python 执行器。

契约与权威分工：
  * `schemas/atlas.plan.schema.json` 是共享契约；
  * Rust `crates/atlas-flow`（`atlas flow validate --plan <path>`）是**唯一权威**；
  * 本模块**只在** validator 返回 `status == "valid"` 后执行，绝不自行绕过。

执行语义：
  * 节点是 typed DAG：`load_batches` → `measure_metric` / `intervene` →
    `compare` / `decide` / `ngram_stats`；
  * `status != "ready"` 的节点**跳过并记录**，不执行；
  * 指标求值**不在 Python 里算**：按 IR 地址取 L1 读数，公式名交给 `atlas`
    求值（`ir_eval`，数学在 formulas/*.atlas）；干预复用 `intervention`（hook 执行 IR 改写）；
  * 指标缺失 / NaN **直接报错**，绝不静默补 0；
  * `compare` 用配对 t 检验（scipy.stats.ttest_rel）+ 固定 seed 的配对
    bootstrap（默认 2000 次）；
  * `run_receipt.json`（`atlas.plan.run/1`）记录 validator receipt、逐节点
    输出/诊断、证据（weight_hash / corpus fingerprint / seed / device / argv）
    与 wall_seconds；决策拒绝时附 `next_action`；
  * 任何落盘都写临时文件后 `os.replace` 原子替换（不产生半截产物）。

`ngram_stats` 的口径（与 `probe_tokens.py` 的 train=前 20 章 / holdout=后 4 章一致）：
  * `unseen_rate` = holdout 中未在 train 出现过的 **unigram 类型数** / holdout unigram 类型数；
  * `hapax_rate` = train 中只出现 1 次的 unigram 类型数 / train unigram 类型数；
  * `bigram_repeat_share` = holdout bigram **出现次数**中能在 train bigram 集合里找到的比例；
  * bigram 只在章内连接（跨章不接）；两轨都**不跑模型前向**。
"""
from __future__ import annotations
from atlas_runtime.py_discipline import default

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple


# 从源码位置找到 Atlas 的 Python 模块。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import intervention as IV                              # noqa: E402
from atlas_runtime import ir_eval                                          # noqa: E402
from atlas_runtime import tensor_capture as TC                           # noqa: E402
from atlas_runtime import tokenview as TV                                 # noqa: E402
from atlas_runtime.commands.train_selfdirect import (                     # noqa: E402
    build_batches, corpus_fingerprint, load_chapters)
from .contract.generated import schema_id, artifact_id
from .flow_plan import (DEFAULT_BIN, FlowError, MissingInput, PlanRejected,   # noqa: F401
                        VALID_STATUS, _extract_json, _receipt_status,
                        ensure_flow_binary, load_plan, plan_sha256,
                        validate_plan_schema, validate_plan_with_rust)

SCHEMA_RUN = artifact_id("plan.run", 1)
# 默认语料：本仓库**没有**语料解析器（`atlas_runtime.paths` 只覆盖模型 / 行集 / 模板等
# handover 工件），所以不猜——只认环境变量 `ATLAS_CORPUS`；未设置即没有默认语料，
# 由 `Executor` 在缺语料时报明确错误（见 Executor.__init__）。
DEFAULT_CORPUS = os.environ.get("ATLAS_CORPUS")


# --------------------------------------------------------------------- 类型化上下文
@dataclass
class DatasetContext:
    """`Dataset` 端口：tokenized 章 + eval batch + tokenizer（模型按需懒加载）。"""
    chapters: List[List[int]]
    holdout_chapters: List[List[int]]
    batches: List[List[List[int]]]
    tokenizer: Any
    device: str
    seed: int
    corpus_path: str
    corpus_fingerprint: str
    model_spec: str
    model: Any = None
    intervention: Optional[Dict[str, Any]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricSeries:
    """`MetricSeries` 端口：逐 batch 的值。"""
    values: List[float]
    mean: float
    n: int


def _series_dict(s: MetricSeries) -> dict:
    return {"values": [float(v) for v in s.values],
            "mean": float(s.mean), "n": int(s.n)}


def _output_json(value: Any) -> Any:
    """运行时对象 ⇒ receipt 可序列化形式（MetricSeries 展开成 {values,mean,n}）。"""
    if isinstance(value, MetricSeries):
        return _series_dict(value)
    return value


def _dataset_summary(ds: DatasetContext) -> dict:
    return {
        "type": "Dataset",
        "n_train_chapters": len(ds.chapters),
        "n_holdout_chapters": len(ds.holdout_chapters),
        "n_batches": len(ds.batches),
        "batch": ds.meta.get("batch"),
        "seq_len": ds.meta.get("seq_len"),
        "n_eval_batches": ds.meta.get("n_eval_batches"),
        "seed": int(ds.seed),
        "device": ds.device,
        "model_loaded": ds.model is not None,
        "intervention": ds.intervention,
        "corpus_fingerprint": ds.corpus_fingerprint,
    }


# --------------------------------------------------------------------- 模型 / 语料
def model_path_of(model_id: str) -> str:
    """spec ⇒ 可装载位置：**由适配器注册表判定**（本执行器不拆前缀）。

    没有适配器认领 ⇒ `NoAdapterClaims` 显式失败；不做「当它是本地路径」的兜底。
    """
    from . import adapters as AD
    return AD.adapter_for(model_id).require().location


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_path_of(model_id))


def load_model(model_id: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM
    if device == "cuda" and not torch.cuda.is_available():
        raise FlowError("计划要求 device=cuda，但 CUDA 不可用")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path_of(model_id), dtype=dtype)
    except TypeError:                      # 旧版 transformers 用 torch_dtype
        model = AutoModelForCausalLM.from_pretrained(
            model_path_of(model_id), torch_dtype=dtype)
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def observed_weight_hash(model) -> str:
    """`declaration.declare` 的 weight_hash 口径（当前 dtype 视图）。"""
    return TV.declaration_weight_hash(model)


# --------------------------------------------------------------------- 节点实现
def build_dataset(params: dict, model_id: str, device: str, seed: int,
                  corpus_path: str, corpus_fp: str) -> DatasetContext:
    n_train = int(params["n_train"])
    n_holdout = int(params["n_holdout"])
    seq_len = int(params["seq_len"])
    batch = int(params["batch"])
    n_eval = int(params.get("n_eval_batches", default("n_eval_batches")))
    if n_eval < 1:
        raise FlowError("n_eval_batches 必须 >= 1，得到 %d" % n_eval)

    tok = load_tokenizer(model_id)        # 模型本身**不**在这里加载
    chapters = load_chapters(corpus_path, tok, n_train + n_holdout,
                             min(64, seq_len))
    if n_holdout:
        holdout = chapters[-n_holdout:]
        train = chapters[:-n_holdout]
    else:
        holdout, train = [], chapters
    if len(train) < 1:
        raise FlowError("训练章不足：%d（要求 >= 1）" % len(train))
    if n_holdout and len(holdout) < 1:
        raise FlowError("留出章不足：%d（要求 >= %d）" % (len(holdout), n_holdout))
    batches = build_batches(train, seq_len, batch, seed=seed)[:n_eval]
    if not batches:
        raise FlowError("没有可评测 batch（seq_len=%d，章数=%d）"
                        % (seq_len, len(train)))
    return DatasetContext(
        chapters=train, holdout_chapters=holdout, batches=batches,
        tokenizer=tok, device=device, seed=seed,
        corpus_path=corpus_path, corpus_fingerprint=corpus_fp,
        model_spec=model_id,
        meta={"batch": batch, "seq_len": seq_len,
              "n_eval_batches": len(batches), "n_train": n_train,
              "n_holdout": n_holdout})


def intervene_dataset(ds: DatasetContext, params: dict, seed: int) -> DatasetContext:
    """把干预规格挂到 Dataset 上；**不在此前向**，由下一个 measure 用 hook 应用。"""
    if ds.intervention is not None:
        raise FlowError("一个 Dataset 只接受一个 intervene 节点（已有 %r）"
                        % (ds.intervention,))
    primitive = params["primitive"]
    if primitive not in IV.PRIMITIVES:
        raise FlowError("未知干预原语 %r（允许：%s）"
                        % (primitive, ", ".join(IV.PRIMITIVES)))
    lo, hi = params["slice"]
    if int(lo) < 0 or int(hi) <= int(lo):
        raise FlowError("干预切片非法：[%r, %r]" % (lo, hi))
    where = params.get("where", "input")
    if where not in ("input", "output"):
        raise FlowError("where 只能是 input/output，得到 %r" % (where,))
    spec = {
        "module": params["module"],
        "where": where,
        "slice": {"dim": [int(lo), int(hi)]},
        "primitive": primitive,
        "seed": int(seed),
    }
    if "scale" in params:
        spec["scale"] = float(params["scale"])
    return replace(ds, intervention=spec)


def measure_series(ds: DatasetContext, metric: dict) -> Tuple[MetricSeries, dict]:
    """逐 batch 在 **IR 地址**上取 L1 读数，指标数学交给 Rust 按 IR 公式求值。

    `metric` = `{"formula": 公式名, "arg": 该张量绑到的形参名, "address": {atom, module, slice?},
    "params": {口径参数}}`。Python 这一侧**不做任何派生算术**（设计 PY-1 / PY-4）：
    数学住在 `crates/atlas-formula/formulas/*.atlas`，由 `atlas` 求值（见 `ir_eval`）。
    accepted 的 intervention 仍通过 hook 生效（那是执行 IR 改写，不是判断）。
    """
    import numpy as np
    if ds.model is None:
        raise FlowError("measure_metric 需要模型，但 Dataset.model 尚未加载")
    formula = metric.get("formula")
    arg = metric.get("arg")
    address = metric.get("address")
    caliber = dict(metric.get("params") or {})
    if not formula or not arg or not isinstance(address, dict):
        raise FlowError("measure_metric 需要 formula/arg/address 三项，收到 %s"
                        % sorted(metric))
    TC.validate_address(address)
    mods = TC.module_map(ds.model)
    act_mods = [address["module"]] if address["atom"] == "act" else []
    spec = ds.intervention
    direction = None
    forwards = 0
    if spec is not None and spec.get("primitive") in ("project_out", "mean_ablate"):
        first = TC.batch_ids(ds.batches[0], ds.device)
        direction = IV.calibration_direction(ds.model, mods, first, spec)
        forwards += 1

    values: List[float] = []
    for batch in ds.batches:
        ids = TC.batch_ids(batch, ds.device)
        if spec is None:
            captured, _out = TC.forward_capture(ds.model, ids, act_mods, modules=mods)
            tensors = {"act": captured}
        else:
            _out, captured, _cost = IV.run_intervention(
                ds.model, ids, mods, spec=spec, direction=direction,
                capture=act_mods)
            tensors = {"act": captured}
        if address["atom"] != "act":
            # 参数 / 梯度桶由 provider 供给；这里只声明了 act provider。
            raise FlowError("measure_metric 的桶 %r 需要对应 provider，本节点只组装了 act"
                            % address["atom"])
        reading = TC.tensor_at(tensors, address)
        args = [(arg, np.asarray(reading, dtype=np.float64).tolist(), "scalar")]
        for name, value in sorted(caliber.items()):
            args.append((name, float(value), "scalar"))
        values.append(float(ir_eval.evaluate(formula, args)))
        forwards += 1
    if not values:
        raise FlowError("没有任何 batch 可测")
    if not all(np.isfinite(v) for v in values):
        raise FlowError("指标出现非有限值：%r（绝不静默替换）" % (values,))
    # 均值是 L2：算式住在公式库（estimator_mean），Python 只交读数（PY-1）。
    series = MetricSeries(values=values,
                          mean=float(ir_eval.evaluate("estimator_mean",
                                                      [("x", values, "scalar")])),
                          n=len(values))
    diag = {"formula": formula, "address": address, "caliber": caliber,
            "intervention": spec,
            "forward_calls": forwards}
    return series, diag


def compare_series(params: dict, base: MetricSeries, after: MetricSeries,
                   seed: int) -> dict:
    """配对 t 检验 + 固定 seed 的配对 bootstrap；delta = mean(after) - mean(base)。"""
    import numpy as np
    if params.get("method") != "paired_t":
        raise FlowError("compare 只支持 method=paired_t，得到 %r"
                        % (params.get("method"),))
    if not isinstance(base, MetricSeries) or not isinstance(after, MetricSeries):
        raise FlowError("compare 需要两个 MetricSeries")
    n = int(base.n)
    if n != int(after.n) or n < 2:
        raise FlowError("配对样本数不一致或过小：base=%d after=%d"
                        % (base.n, after.n))
    a = np.asarray(base.values, dtype=np.float64)
    b = np.asarray(after.values, dtype=np.float64)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise FlowError("compare 输入含非有限值（绝不静默替换）")
    from scipy import stats

    res = stats.ttest_rel(b, a)
    p = float(res.pvalue)
    if not np.isfinite(p):
        raise FlowError("ttest_rel 返回非有限 p=%r（样本退化，不静默替换）" % (p,))
    deltas = b - a
    # mean(after-base) 与 mean(after)-mean(base) 数学相同；算式仍交公式库求值（PY-1）。
    delta = float(ir_eval.evaluate("estimator_mean", [("x", deltas.tolist(), "scalar")]))
    bootstrap = int(params["bootstrap"])
    rng = np.random.RandomState(int(seed))
    idx = rng.randint(0, n, size=(bootstrap, n))
    means = deltas[idx].mean(axis=1)
    ci_low = float(np.percentile(means, 2.5))
    ci_high = float(np.percentile(means, 97.5))
    return {
        "delta": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p": p,
        "alpha": float(params["alpha"]),
        "n_pairs": n,
        "method": "paired_t+bootstrap",
        "bootstrap": bootstrap,
        "bootstrap_seed": int(seed),
        "t_stat": float(res.statistic),
    }


def decide(params: dict, value: dict) -> dict:
    """决策规则（纯函数）。"""
    rule = params["rule"]
    threshold = float(params["min_abs_delta"])
    if rule == "p_lt_alpha_and_abs_delta_ge":
        p = float(value["p"])
        delta = float(value["delta"])
        alpha = float(value["alpha"])
        accept = bool(p < alpha and abs(delta) >= threshold)
        reason = ("p=%.6g %s alpha=%.6g；|delta|=%.6g %s min_abs_delta=%.6g"
                  % (p, "<" if p < alpha else ">=", alpha,
                     abs(delta), ">=" if abs(delta) >= threshold else "<",
                     threshold))
    elif rule == "coverage_unseen_ge":
        rate = float(value["unseen_rate"])
        accept = bool(rate >= threshold)
        reason = ("unseen_rate=%.6g %s min_abs_delta=%.6g"
                  % (rate, ">=" if accept else "<", threshold))
    else:
        raise FlowError("未知决策规则 %r" % (rule,))
    out = {
        "accept": accept,
        "reason": reason,
        "rule": rule,
        "min_abs_delta": threshold,
        "inputs": dict(value),
    }
    for key in ("p", "alpha", "delta", "n_pairs", "unseen_rate"):
        if key in value:
            out[key] = value[key]
    return out


def compute_ngram_stats(params: dict, ds: DatasetContext) -> dict:
    """Python 端 unigram/bigram 覆盖统计（无任何模型前向）。"""
    n = int(params.get("n", default("n")))
    if n != 2:
        raise FlowError("ngram_stats 执行端目前只支持 n=2，得到 %d" % n)
    if not ds.chapters or not ds.holdout_chapters:
        raise FlowError("ngram_stats 需要非空 train/holdout 章")

    def bigrams(chapters: Sequence[Sequence[int]]) -> Counter:
        c: Counter = Counter()
        for ch in chapters:
            c.update(zip(ch, ch[1:]))
        return c

    train_counts: Counter = Counter(t for ch in ds.chapters for t in ch)
    hold_counts: Counter = Counter(t for ch in ds.holdout_chapters for t in ch)
    train_bg = bigrams(ds.chapters)
    hold_bg = bigrams(ds.holdout_chapters)

    train_tokens = int(sum(train_counts.values()))
    hold_tokens = int(sum(hold_counts.values()))
    unique_train = int(len(train_counts))
    unique_hold = int(len(hold_counts))
    if unique_train == 0 or unique_hold == 0:
        raise FlowError("覆盖统计退化：unique_train=%d unique_holdout=%d"
                        % (unique_train, unique_hold))

    unseen = sum(1 for tok in hold_counts if tok not in train_counts)
    hapax = sum(1 for tok, c in train_counts.items() if c == 1)
    hold_bg_total = int(sum(hold_bg.values()))
    repeat_occ = sum(c for bg, c in hold_bg.items() if bg in train_bg)

    def _ratio(x: int, y: int, unit: str) -> float:
        """计数比是 L2：交公式库 ``ratio`` 求值（PY-1），Python 只交计数。"""
        return float(ir_eval.evaluate("ratio", [("x", x, unit), ("y", y, unit)],
                                      out_unit="ratio"))

    return {
        "n": n,
        "train_tokens": train_tokens,
        "holdout_tokens": hold_tokens,
        "unseen_rate": _ratio(unseen, unique_hold, "count"),
        "hapax_rate": _ratio(hapax, unique_train, "count"),
        "bigram_repeat_share": (_ratio(repeat_occ, hold_bg_total, "count")
                                if hold_bg_total else 0.0),
        "unique_train": unique_train,
        "unique_holdout": unique_hold,
    }


# --------------------------------------------------------------------- 执行器
def _topological_order(nodes: Sequence[dict]) -> List[dict]:
    """按 inputs 做拓扑排序（同层保持计划顺序）；有环/未知输入 ⇒ 报错。"""
    by_id = {n["id"]: n for n in nodes}
    index = {n["id"]: i for i, n in enumerate(nodes)}
    indeg = {n["id"]: 0 for n in nodes}
    children: Dict[str, List[str]] = {n["id"]: [] for n in nodes}
    for n in nodes:
        for inp in n.get("inputs") or []:
            parent = inp.get("node")
            if parent not in by_id:
                raise FlowError("节点 %r 引用了未知输入节点 %r"
                                % (n["id"], parent))
            indeg[n["id"]] += 1
            children[parent].append(n["id"])
    ready = sorted([nid for nid, d in indeg.items() if d == 0],
                   key=lambda x: index[x])
    out: List[dict] = []
    while ready:
        nid = ready.pop(0)
        out.append(by_id[nid])
        for child in sorted(children[nid], key=lambda x: index[x]):
            indeg[child] -= 1
            if indeg[child] == 0:
                ready.append(child)
        ready.sort(key=lambda x: index[x])
    if len(out) != len(nodes):
        raise FlowError("计划 DAG 有环（拓扑排序只覆盖 %d/%d 个节点）"
                        % (len(out), len(nodes)))
    return out


class Executor:
    """按计划跑节点，产出 `atlas.plan.run/1` receipt。"""

    def __init__(self, plan: dict, plan_path: str = "", device: str = "cuda",
                 argv: Optional[Sequence[str]] = None,
                 corpus_path: Optional[str] = None,
                 bin_path: str = DEFAULT_BIN):
        self.plan = plan
        self.plan_path = os.path.abspath(plan_path) if plan_path else ""
        self.sha256 = plan_sha256(self.plan_path) if self.plan_path else ""
        self.device = device
        self.argv = list(argv) if argv is not None else list(sys.argv)
        self.bin_path = bin_path
        self.seed = int(plan["meta"]["seed"])
        self.model_id = plan["meta"]["model"]["id"]
        self.model_hash_declared = plan["meta"]["model"]["weight_hash"]
        self.corpus = plan["meta"]["corpus"]
        self.corpus_path = corpus_path or self.corpus.get("id") or DEFAULT_CORPUS
        if not self.corpus_path or not os.path.isfile(str(self.corpus_path)):
            if self.corpus_path and DEFAULT_CORPUS and os.path.isfile(DEFAULT_CORPUS):
                raise FlowError("找不到语料 %r（计划 corpus.id 需要是可读路径，"
                                "或用 --corpus 指定）" % (self.corpus_path,))
            raise FlowError("找不到语料 %r（可用 --corpus 或环境变量 ATLAS_CORPUS 指定）"
                            % (self.corpus_path,))
        self.corpus_path = os.path.abspath(str(self.corpus_path))

        self.datasets: Dict[str, DatasetContext] = {}
        self.outputs: Dict[str, Dict[str, Any]] = {}
        self.node_receipts: Dict[str, dict] = {}
        self.skipped: List[dict] = []
        self._model = None
        self._tokenizer = None
        self.model_hash_observed: Optional[str] = None
        self.actual_forward = 0
        self.next_action: Optional[dict] = None
        self.corpus_fp_observed: Optional[str] = None

    # ---- 资源（惰性）----
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self.model_id)
        return self._tokenizer

    def attach_model(self, ds: DatasetContext) -> DatasetContext:
        """仅在 measure 节点需要时加载模型，并核对声明的 weight_hash。"""
        if ds.model is not None:
            return ds
        if self._model is None:
            self._model = load_model(self.model_id, self.device)
            self.model_hash_observed = observed_weight_hash(self._model)
            if self.model_hash_observed != self.model_hash_declared:
                raise FlowError(
                    "模型 weight_hash 不匹配：计划声明 %r，实测 %r（device=%s）"
                    % (self.model_hash_declared, self.model_hash_observed,
                       self.device))
        ds.model = self._model
        return ds

    # ---- 输入解析 ----
    def _input_values(self, node: dict,
                      expected: Sequence[str]) -> List[Tuple[str, Any]]:
        """⇒ [(父节点 id, 该端口的值)]；端口缺失 ⇒ MissingInput。"""
        inputs = node.get("inputs") or []
        if len(inputs) != len(expected):
            raise FlowError("节点 %r 需要 %d 个输入，计划给了 %d"
                            % (node["id"], len(expected), len(inputs)))
        out = []
        for inp, want in zip(inputs, expected):
            parent, port = inp["node"], inp["port"]
            if parent not in self.outputs:
                raise MissingInput("输入节点 %r 未执行" % (parent,))
            produced = self.outputs[parent]
            if port not in produced:
                raise MissingInput("输入节点 %r 没有端口 %r（有：%s）"
                                   % (parent, port, ", ".join(sorted(produced))))
            # 端口类型核对（来自计划声明）
            parent_node = next(n for n in self.plan["nodes"] if n["id"] == parent)
            ptype = next((o["type"] for o in parent_node["outputs"]
                          if o["port"] == port), None)
            if ptype is not None and ptype != want:
                raise FlowError("端口类型不匹配：%s.%s 是 %s，本节点需要 %s"
                                % (parent, port, ptype, want))
            out.append((parent, produced[port]))
        return out

    # ---- 主流程 ----
    def execute(self, validator_receipt: Optional[dict] = None) -> dict:
        started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        t0 = time.time()
        self.corpus_fp_observed = corpus_fingerprint(self.corpus_path)
        declared_fp = str(self.corpus.get("fingerprint", ""))
        if declared_fp and declared_fp != self.corpus_fp_observed:
            raise FlowError("语料指纹不匹配：计划声明 %r，实测 %r（%s）"
                            % (declared_fp, self.corpus_fp_observed,
                               self.corpus_path))

        # validator 的有效节点状态（含依赖传播）优先于计划里的声明状态
        effective: Dict[str, dict] = {}
        if isinstance(validator_receipt, dict):
            for nr in validator_receipt.get("nodes") or []:
                if isinstance(nr, dict) and nr.get("id"):
                    effective[str(nr["id"])] = nr

        failed = False
        for node in _topological_order(self.plan["nodes"]):
            nid, op = node["id"], node["op"]
            n0 = time.time()
            eff = effective.get(nid) or {}
            status = eff.get("status", node.get("status"))
            if status != "ready":
                reason = (eff.get("reason") or node.get("reason")
                          or "status=%s" % status)
                self.node_receipts[nid] = {
                    "op": op, "status": "skipped", "outputs": {},
                    "diagnostics": {"reason": reason}, "seconds": 0.0}
                self.skipped.append({"node": nid, "reason": reason})
                continue
            try:
                outs, diag = self._run_node(node)
                self.outputs[nid] = outs
                self.node_receipts[nid] = {
                    "op": op, "status": "ok",
                    "outputs": {k: _output_json(v) for k, v in outs.items()},
                    "diagnostics": diag, "seconds": round(time.time() - n0, 3)}
            except MissingInput as exc:
                self.node_receipts[nid] = {
                    "op": op, "status": "skipped", "outputs": {},
                    "diagnostics": {"reason": str(exc)},
                    "seconds": round(time.time() - n0, 3)}
                self.skipped.append({"node": nid, "reason": str(exc)})
            except Exception as exc:                      # noqa: BLE001
                failed = True
                self.node_receipts[nid] = {
                    "op": op, "status": "failed", "outputs": {},
                    "diagnostics": {"error": str(exc),
                                    "traceback": traceback.format_exc()},
                    "seconds": round(time.time() - n0, 3)}
        wall = time.time() - t0

        planned = sum(int(n.get("cost", {})["forward"])
                      for n in self.plan["nodes"] if n.get("status") == "ready")
        receipt = {
            "schema": SCHEMA_RUN,
            "plan": self.plan_path,
            "plan_sha256": self.sha256 or None,
            "validator": validator_receipt,
            "status": "failed" if failed else "ok",
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "wall_seconds": round(wall, 3),
            "device": self.device,
            "argv": self.argv,
            "nodes": self.node_receipts,
            "skipped": self.skipped,
            "budget": {
                "max_forward": int(self.plan["meta"]["budget"]["max_forward"]),
                "planned_forward": int(planned),
                "actual_forward": int(self.actual_forward),
            },
            "evidence": {
                "seed": self.seed,
                "device": self.device,
                "argv": self.argv,
                "model": {
                    "id": self.model_id,
                    "weight_hash_declared": self.model_hash_declared,
                    "weight_hash_observed": self.model_hash_observed,
                    "match": (None if self.model_hash_observed is None
                              else self.model_hash_observed == self.model_hash_declared),
                },
                "corpus": {
                    "id": self.corpus.get("id"),
                    "path": self.corpus_path,
                    "fingerprint_declared": declared_fp,
                    "fingerprint_observed": self.corpus_fp_observed,
                    "match": declared_fp == self.corpus_fp_observed,
                },
            },
        }
        if self.next_action is not None:
            receipt["next_action"] = self.next_action
        return receipt

    def _run_node(self, node: dict) -> Tuple[Dict[str, Any], dict]:
        op, params, nid = node["op"], node["params"], node["id"]

        def _load_batches():
            if node.get("inputs"):
                raise FlowError("load_batches 不接受输入")
            ds = build_dataset(
                params, self.model_id, self.device, self.seed,
                self.corpus_path, self.corpus_fp_observed or "")
            self.datasets[nid] = ds
            return {"dataset": _dataset_summary(ds)}, {
                "n_batches": len(ds.batches)}

        def _intervene():
            ((parent, _),) = self._input_values(node, ["Dataset"])
            src = self.datasets.get(parent)
            if src is None:
                raise MissingInput("输入 Dataset 节点 %r 没有上下文" % (parent,))
            ds = intervene_dataset(src, params, self.seed)
            self.datasets[nid] = ds
            return {"dataset": _dataset_summary(ds)}, {
                "intervention": ds.intervention}

        def _measure_metric():
            ((parent, _),) = self._input_values(node, ["Dataset"])
            ds = self.datasets.get(parent)
            if ds is None:
                raise MissingInput("输入 Dataset 节点 %r 没有上下文" % (parent,))
            ds = self.attach_model(ds)
            series, diag = measure_series(ds, params["metric"])
            self.actual_forward += int(diag["forward_calls"])
            return {"series": series}, diag

        def _compare():
            pairs = self._input_values(node, ["MetricSeries", "MetricSeries"])
            base, after = pairs[0][1], pairs[1][1]
            delta = compare_series(params, base, after, self.seed)
            return {"delta": delta}, {"method": delta["method"]}

        def _decide():
            types = _parent_output_types(self.plan, node)
            ((_, value),) = self._input_values(
                node, [types[0] if types else "Delta"])
            decision = decide(params, value)
            if not decision["accept"]:
                self.next_action = {
                    "node": nid,
                    "action": "reject_hypothesis",
                    "rule": decision["rule"],
                    "reason": decision["reason"],
                    "observed": dict(decision.get("inputs") or {}),
                }
            return {"decision": decision}, {"accept": decision["accept"]}

        def _ngram_stats():
            ((parent, _),) = self._input_values(node, ["Dataset"])
            ds = self.datasets.get(parent)
            if ds is None:
                raise MissingInput("输入 Dataset 节点 %r 没有上下文" % (parent,))
            cov = compute_ngram_stats(params, ds)
            # 让证据里能记录本轮实际用了多少章
            ds.meta["ngram_stats"] = {"train_tokens": cov["train_tokens"],
                                      "holdout_tokens": cov["holdout_tokens"]}
            return {"coverage": cov}, {
                "train_tokens": cov["train_tokens"],
                "holdout_tokens": cov["holdout_tokens"]}

        # op ⇒ 执行函数（查表，不是 name-dispatch 链；PY-4）。
        handlers = {"load_batches": _load_batches, "intervene": _intervene,
                    "measure_metric": _measure_metric, "compare": _compare,
                    "decide": _decide, "ngram_stats": _ngram_stats}
        handler = handlers.get(op)
        if handler is None:
            raise FlowError("未知节点 op %r（节点 %r）" % (op, nid))
        return handler()


def _parent_output_types(plan: dict, node: dict) -> List[str]:
    """本节点输入端口在父节点上声明的类型（用于 decide 的 Delta/Coverage 判定）。"""
    nodes = {n["id"]: n for n in plan["nodes"]}
    out = []
    for inp in node.get("inputs") or []:
        parent = nodes.get(inp["node"])
        if parent is None:
            continue
        out.extend(o["type"] for o in parent["outputs"]
                   if o["port"] == inp["port"])
    return out


# --------------------------------------------------------------------- 原子落盘
def write_json_atomic(path: str, obj: Any) -> str:
    """同目录临时文件 + fsync + os.replace（绝不留下半截输出）。"""
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def has_decision(receipt: dict) -> Optional[dict]:
    """返回 receipt 中的 Decision（有多个时取最后一个）。"""
    got = None
    for rec in (receipt.get("nodes") or {}).values():
        if rec.get("op") == "decide" and rec.get("status") == "ok":
            got = rec["outputs"].get("decision")
    return got
