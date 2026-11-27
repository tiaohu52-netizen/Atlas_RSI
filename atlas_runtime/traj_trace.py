#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""traj_trace.py -- 训练侧只读轨迹测量（``atlas.traj_trace/1``）

职责边界
--------
这里**只测量**：在训练运行时既有的 eval 节奏上，对同一留出切分记录
逐位置 top-1 命中、逐位置 NLL、逐位置预测熵与逐章聚合读数。
判定（ρ/κ/分叉/饱和）全部在 Rust 审计侧，本模块不做任何训练决策。

t=0 门
------
写 trace 前先用 probe 的 ``eval.baseline_nll/hit`` 校验同一份留出切分；
不一致立即报错，避免训练结束后才发现切分错位。probe 的
``model/corpus/weight_hash/stream_sha256`` 直接写进 trace bindings，
Rust 侧据此拒绝跨模型/跨语料拼接。
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
from .contract.generated import schema_id, SCHEMA_IDS
from . import ir_doc, ir_eval, ir_fold

SCHEMA = schema_id("traj_trace")
COMPUTATION_SCHEMA = SCHEMA_IDS["computation"]

#: 重依赖惰性导入（PY-10：模块导入不拉起 torch，也不碰模型）。
def _torch():
    import torch
    return torch


#: 熵的底：**口径参数**（2 ⇒ bit，与原实现 ``/math.log(2)`` 同一条换算）。
#: 它作为 IR 输入进声明，不写死在算术里（PY-6）；调用方可覆盖。
ENTROPY_BASE = 2.0

NLL_TOLERANCE = 1e-2
HIT_TOLERANCE = 5e-3
# top-k 命中在 k 的边界上对数值精度敏感：probe 用 fp32、训练 trace 用 bfloat16，
# 同一个 token 可能因末位排序抖动跨过第 k 名。0.02 只吸收这种边界抖动，
# 不足以掩盖 k 档错位（相邻档的典型差距在 0.05 以上）。
TOPK_TOLERANCE = 0.02


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(
        microsecond=0).isoformat().replace("+00:00", "Z")


def probe_bindings(probe_path: str, stream_path: Optional[str] = None) -> Dict[str, Any]:
    """读 probe 并核对流文件字节哈希；返回 trace bindings 的静态部分。"""
    with open(probe_path, "rb") as handle:
        raw = handle.read()
    probe = json.loads(raw.decode("utf-8"))
    if probe.get("schema") != schema_id("probe"):
        raise ValueError("probe schema 不是 atlas.probe/1")
    if stream_path is None:
        stream_path = str(probe["corpus"]["stream"])
    stream_sha = _sha256_file(stream_path)
    declared = str(probe["corpus"]["stream_sha256"]).split(":")[-1]
    if stream_sha != declared:
        raise ValueError(
            "流文件 sha256 %s 与 probe 声明 %s 不一致" % (stream_sha, declared))
    return {
        "probe_sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "stream_sha256": stream_sha,
        "model_id": probe["model"]["id"],
        "weight_hash": probe["model"]["weight_hash"],
        "corpus_id": probe["corpus"]["id"],
        "vocab_size": int(probe["model"]["vocab_size"]),
        "train_chapters": int(probe["corpus"]["train_chapters"]),
        "holdout_chapters": int(probe["corpus"]["holdout_chapters"]),
        "probe": probe,
    }


def _chapter_document(logits: Sequence[Sequence[float]], target: Sequence[int],
                      base: float) -> Dict[str, Any]:
    """一章的 **IR 计算文档**：逐位置 NLL / 逐位置熵 / 逐位置 top-1 命中位 + 两条章内均值。

    这份文档就是原来的 Python 算术（``F.log_softmax`` + ``-Σp·log p`` / ln2 + topk 比较）
    的替代品：**算式只在 ``crates/atlas-formula/formulas/model_math.atlas`` 里有一份**，
    这里只点名公式并把 L1 读数接上（设计 §3.2 PY-1）。章内均值与跨章宏平均也走同一条路
    （``atlas.estimator_mean``），Python 不再 ``sum(...)/len(...)``。

    ``base`` 是熵的底（口径输入，PY-6：换算因子进声明，不进实现）。
    对齐事实（``logits[i]`` 预测 ``target[i]``，即原序列去掉首个 token）写在 meta 里。
    """
    doc = ir_doc.Document("ir.traj.chapter", meta={
        "alignment": "logits[:, :-1] 对位 target = ids[:, 1:]（移位在读数搬运阶段做完）",
        "why": "逐位置 NLL / 熵 / 命中位都是 L2：由 logits 算出，不再访问模型",
        "formula_home": "crates/atlas-formula/formulas/model_math.atlas",
    })
    doc.add_input(ir_doc.input_value("logits", [list(r) for r in logits],
                                     unit="scalar", role="readout"))
    doc.add_input(ir_doc.input_value("target", [int(v) for v in target],
                                     unit="index", role="readout"))
    doc.add_input(ir_doc.input_value("base", float(base), unit="scalar", role="caliber"))
    for item in (
        ir_fold.node("nll", "nll",
                     [("logits", "logits"), ("target", "target")], "scalar[pos]"),
        ir_fold.node("nll_mean", "estimator_mean", [("x", "node:nll")], "scalar"),
        ir_fold.node("entropy", "softmax_entropy_rows", [("logits", "logits")], "scalar[pos]"),
        ir_fold.node("entropy_bits", "entropy_rows_in_base",
                     [("x", "node:entropy"), ("base", "base")], "scalar[pos]"),
        ir_fold.node("hit_flags", "hit_flags",
                     [("logits", "logits"), ("target", "target")], "flag[pos]"),
        ir_fold.node("hit_share", "flag_share", [("flags", "node:hit_flags")], "share"),
    ):
        doc.add_node(item)
    for item in (
        ir_doc.output_value("o.nll", "nll", "nll_per_position"),
        ir_doc.output_value("o.nll_mean", "nll_mean", "nll"),
        ir_doc.output_value("o.entropy_bits", "entropy_bits", "entropy_bits"),
        ir_doc.output_value("o.hit_flags", "hit_flags", "hit_flags"),
        ir_doc.output_value("o.hit_share", "hit_share", "hit"),
    ):
        doc.add_output(item)
    return doc.build()


def _macro_document(chapter_values: Sequence[float], unit: str,
                    quantity: str) -> Dict[str, Any]:
    """跨章宏平均：把各章已经求得的章内读数交给 ``atlas.estimator_mean`` 再折一次。"""
    doc = ir_doc.Document("ir.traj.macro", meta={
        "why": "测量级读数按章宏平均（与 probe / Rust 侧 macro-by-chapter 同口径）",
        "quantity": quantity,
    })
    doc.add_input(ir_doc.input_value("x", [float(v) for v in chapter_values], unit=unit))
    doc.add_node(ir_fold.node("m", "estimator_mean", [("x", "x")], unit))
    doc.add_output(ir_doc.output_value("out", "m", quantity))
    return doc.build()


def measure(model, chapters: Sequence[Sequence[int]], device: str,
            topk: int = 8, entropy_base: float = ENTROPY_BASE) -> Dict[str, Any]:
    """全章 teacher-forced 测量；与 probe 的逐位置顺序一致（每章去掉首 token）。

    **算术在 Rust**：一次前向只交出 L1（logits 与目标 id），逐位置 NLL、逐位置熵、
    top-1 命中位与各级均值都由 :func:`_chapter_document` 那份 ``atlas.computation/2``
    经 ``atlas compute run`` 求得（设计 §3.2 PY-1；本函数原来用 ``F.log_softmax`` /
    ``-Σp·log p`` / ``topk`` 在 Python 里算，是违例）。

    ``topk`` 记录累积集合命中位（供审计侧与理想轨迹的集合值 R0 同口径比对）。
    **k≥2 的那一份本版本产不出来**：它需要「目标值排在第几名」，而比较内核不做按名字的
    广播（``scalar[pos,vocab] > scalar[pos]`` 被判秩不成立），公式库里没有这条内核 ⇒
    ``hit_bits_at_k`` 交 ``None`` 并记进 ``missing``，不在 Python 里代算，也不把问题删掉
    （登记见 ``atlas_runtime/data/summary_formulas.json`` 的 ``needs_formula``）。
    """
    torch = _torch()
    import torch.nn.functional as _F        # 只为搬运读数，不用它做算术

    if topk < 2:
        raise ValueError("topk 必须 >= 2：k=1 已由 hit_bits 单独记录")
    per_chapter: List[Dict[str, Any]] = []
    hit_bits: List[str] = []
    entropies: List[float] = []
    nlls: List[float] = []
    chapter_nll: List[float] = []
    chapter_hit: List[float] = []
    with torch.no_grad():
        for chapter in chapters:
            ids = torch.tensor([list(chapter)], device=device)
            if ids.shape[1] < 2:
                raise ValueError("留出章长度 < 2，无法形成目标位置")
            out = model(input_ids=ids)
            logits = out.logits if hasattr(out, "logits") else out[0]
            shifted = logits[:, :-1].detach().to("cpu").to(torch.float32)
            if int(shifted.shape[0]) != 1:
                raise ValueError("轨迹测量按章单行进行，得到 batch=%d（不猜该取哪一行）"
                                 % int(shifted.shape[0]))
            # 搬运：搬到 CPU、定 dtype、去掉不参与评测的首行位置。不做任何归约或对数。
            rows = shifted.reshape(int(shifted.shape[1]),
                                   int(shifted.shape[-1])).tolist()
            target = ids[:, 1:].detach().to("cpu").to(torch.int64).reshape(-1).tolist()
            del out, logits, ids
            folded = ir_fold.run_document(_chapter_document(rows, target, entropy_base))
            position_nll = [float(v) for v in folded["o.nll"]["value"]]
            position_entropy = [float(v) for v in folded["o.entropy_bits"]["value"]]
            flags = [float(v) for v in folded["o.hit_flags"]["value"]]
            if len(position_nll) != len(target) or len(position_entropy) != len(target):
                raise ValueError("IR 求值回来的逐位置读数长度与目标位置数不一致")
            hit_bits.append("".join("1" if value else "0" for value in flags))
            entropies.extend(position_entropy)
            nlls.extend(position_nll)
            chapter_nll.append(float(folded["o.nll_mean"]["value"]))
            chapter_hit.append(float(folded["o.hit_share"]["value"]))
            per_chapter.append({
                "nll": float(folded["o.nll_mean"]["value"]),
                "hit": float(folded["o.hit_share"]["value"]),
                "n_tokens": int(len(target)),
                "derivation": {"nll": folded["o.nll_mean"]["derivation"],
                               "hit": folded["o.hit_share"]["derivation"],
                               "entropy": folded["o.entropy_bits"]["derivation"]},
            })
    if not per_chapter:
        raise ValueError("没有留出章可测量")
    macro_nll = ir_fold.run_document(_macro_document(chapter_nll, "scalar", "nll"))
    macro_hit = ir_fold.run_document(_macro_document(chapter_hit, "scalar", "hit"))
    missing = []
    if topk > 1:
        missing.append({"quantity": "hit_bits_at_k",
                        "reason": "needs_formula: %s" % ir_fold.needs_formula("topk_membership")})
    return {
        "nll": float(macro_nll["out"]["value"]),
        "hit": float(macro_hit["out"]["value"]),
        "per_chapter": per_chapter,
        "hit_bits": "".join(hit_bits),
        "hit_bits_at_k": None,
        "missing": missing,
        "entropy_bits": entropies,
        "nll_per_position": nlls,
        "entropy_base": float(entropy_base),
        "derivation": {"nll": macro_nll["out"]["derivation"],
                       "hit": macro_hit["out"]["derivation"]},
    }


def verify_t0(measurement: Dict[str, Any], probe: Dict[str, Any]) -> None:
    """t=0 测量必须与 probe 基线同切分、同口径。"""
    expected = int(probe["eval"]["n_tokens"])
    got = sum(int(c["n_tokens"]) for c in measurement["per_chapter"])
    if got != expected:
        raise ValueError(
            "t=0 目标位置数 %d != probe n_tokens %d（切分不一致）" % (got, expected))
    lens = [int(c["n_tokens"]) for c in measurement["per_chapter"]]
    probe_lens = [int(c["n_tokens"]) for c in probe["eval"]["per_chapter"]]
    if lens != probe_lens:
        raise ValueError("t=0 逐章 token 数与 probe 不一致")
    if abs(measurement["nll"] - float(probe["eval"]["baseline_nll"])) > NLL_TOLERANCE:
        raise ValueError(
            "t=0 nll %.6f 与 probe 基线 %.6f 偏差超过 %g"
            % (measurement["nll"], probe["eval"]["baseline_nll"], NLL_TOLERANCE))
    if abs(measurement["hit"] - float(probe["eval"]["baseline_hit"])) > HIT_TOLERANCE:
        raise ValueError(
            "t=0 hit %.6f 与 probe 基线 %.6f 偏差超过 %g"
            % (measurement["hit"], probe["eval"]["baseline_hit"], HIT_TOLERANCE))
    rows = measurement.get("hit_bits_at_k")
    if rows is not None:
        if len(rows) < 2 or rows[0] != measurement["hit_bits"]:
            raise ValueError("t=0 hit_bits_at_k 首档与 hit_bits 不一致")
        if any(len(row) != expected for row in rows):
            raise ValueError("t=0 hit_bits_at_k 长度与目标位置数不一致")
        probe_rows = probe["eval"].get("holdout_hits_at_k")
        if probe_rows is not None:
            if len(probe_rows) != len(rows):
                raise ValueError(
                    "t=0 top-k 档数 %d != probe %d" % (len(rows), len(probe_rows)))
            for ki, (got, want) in enumerate(zip(rows, probe_rows)):
                got_rate = _macro_hit(got, measurement["per_chapter"])
                want_rate = _macro_hit(want, probe["eval"]["per_chapter"])
                if abs(got_rate - want_rate) > TOPK_TOLERANCE:
                    raise ValueError(
                        "t=0 top-%d 命中 %.6f 与 probe %.6f 偏差超过 %g"
                        % (ki + 1, got_rate, want_rate, TOPK_TOLERANCE))


def _macro_hit(bits: str, chapters: Sequence[Dict[str, Any]]) -> float:
    """按章命中率的再平均；与 probe / Rust 侧 macro-by-chapter 同口径。"""
    offset = 0
    means: List[float] = []
    for chapter in chapters:
        n = int(chapter["n_tokens"])
        chunk = bits[offset:offset + n]
        if n > 0:
            n_hits = sum(1 for value in chunk if value == "1")
            means.append(float(ir_eval.evaluate(
                "ratio", [("x", n_hits, "count"), ("y", n, "count")], out_unit="ratio")))
        offset += n
    if not means:
        return 0.0
    return float(ir_eval.evaluate("estimator_mean", [("x", means, "ratio")],
                                  out_unit="ratio"))


def _finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s 不是有限数：%r" % (label, value))
    return number


class TraceRecorder:
    """累积测量，可在每次 eval 后原子发布当前可读轨迹。"""

    def __init__(self, path: str, bindings: Dict[str, Any], *,
                 train_chapters: int, holdout_chapters: int,
                 vocab_size: int, method: str, steps: int, eval_every: int,
                 seed: int, rank: Optional[int] = None,
                 lr: Optional[float] = None, note: str = "", live: bool = False) -> None:
        probe = bindings["probe"]
        if int(probe["corpus"]["train_chapters"]) != int(train_chapters):
            raise ValueError(
                "trace 的 train_chapters=%d 与 probe=%s 不一致"
                % (train_chapters, probe["corpus"]["train_chapters"]))
        if int(probe["corpus"]["holdout_chapters"]) != int(holdout_chapters):
            raise ValueError(
                "trace 的 holdout_chapters=%d 与 probe=%s 不一致"
                % (holdout_chapters, probe["corpus"]["holdout_chapters"]))
        if int(bindings["vocab_size"]) != int(vocab_size):
            raise ValueError("trace 的 vocab_size 与 probe 不一致")
        self.path = path
        self.live = live
        self.bindings = {
            "model_id": bindings["model_id"],
            "weight_hash": bindings["weight_hash"],
            "corpus_id": bindings["corpus_id"],
            "stream_sha256": bindings["stream_sha256"],
            "probe_sha256": bindings["probe_sha256"],
            "train_chapters": int(train_chapters),
            "holdout_chapters": int(holdout_chapters),
            "n_positions": int(probe["eval"]["n_tokens"]),
            "vocab_size": int(vocab_size),
        }
        self.probe = probe
        self.run = {
            "method": method,
            "steps": int(steps),
            "eval_every": int(eval_every),
            "seed": int(seed),
            "rank": None if rank is None else int(rank),
            "lr": None if lr is None else float(lr),
            "best_step": None,
            "note": note,
        }
        self.steps: List[Dict[str, Any]] = []

    def align(self, chapters: Sequence[Sequence[int]]) -> List[List[int]]:
        """把训练侧留出章对齐到 probe 测量时的前缀长度。

        probe 在写流之前会把每章截到自己的 ``seq_len``；训练脚本可能用更大的
        ``seq_len`` 装载同一批章。审计要求逐位置一致，因此这里按 probe 的
        ``per_chapter.n_tokens + 1`` 截前缀，而不是假设两个 seq_len 相同。
        """
        lens = [int(c["n_tokens"]) + 1 for c in self.probe["eval"]["per_chapter"]]
        if len(chapters) != len(lens):
            raise ValueError(
                "训练留出章数 %d != probe 留出章数 %d"
                % (len(chapters), len(lens)))
        aligned = []
        for chapter, size in zip(chapters, lens):
            if len(chapter) < size:
                raise ValueError(
                    "留出章长度 %d 小于 probe 测量长度 %d（不是同一份语料/切分）"
                    % (len(chapter), size))
            aligned.append(list(chapter[:size]))
        return aligned

    def add(self, step: int, measurement: Dict[str, Any],
            train_loss: Optional[float]) -> None:
        if int(step) > self.run["steps"]:
            raise ValueError("trace step 超过 run.steps")
        if self.steps and int(step) <= int(self.steps[-1]["step"]):
            raise ValueError("trace step 必须严格递增")
        if int(step) != 0 and int(step) % self.run["eval_every"] != 0:
            raise ValueError("trace step 不是 eval_every 的整数倍")
        if not self.steps:
            verify_t0(measurement, self.probe)
            if int(step) != 0:
                raise ValueError("trace 第一个 step 必须是 0")
        n_positions = self.bindings["n_positions"]
        if len(measurement["hit_bits"]) != n_positions:
            raise ValueError("hit_bits 长度与 probe n_tokens 不一致")
        rows = measurement.get("hit_bits_at_k")
        if rows is not None:
            if len(rows) < 2 or rows[0] != measurement["hit_bits"]:
                raise ValueError("hit_bits_at_k 首档必须等于 hit_bits")
            for ki, row in enumerate(rows):
                if len(row) != n_positions:
                    raise ValueError("hit_bits_at_k 长度与 probe n_tokens 不一致")
                if set(row) - {"0", "1"}:
                    raise ValueError("hit_bits_at_k 只能含 0/1")
                if ki and any(p == "1" and c != "1"
                              for p, c in zip(rows[ki - 1], row)):
                    raise ValueError("hit_bits_at_k 累积命中必须单调不减")
        if len(measurement["entropy_bits"]) != n_positions:
            raise ValueError("entropy_bits 长度与 probe n_tokens 不一致")
        if len(measurement["nll_per_position"]) != n_positions:
            raise ValueError("nll_per_position 长度与 probe n_tokens 不一致")
        self.steps.append({
            "step": int(step),
            "nll": _finite(measurement["nll"], "nll"),
            "hit": _finite(measurement["hit"], "hit"),
            "per_chapter": [
                {"nll": _finite(c["nll"], "chapter nll"),
                 "hit": _finite(c["hit"], "chapter hit"),
                 "n_tokens": int(c["n_tokens"])}
                for c in measurement["per_chapter"]
            ],
            "hit_bits": measurement["hit_bits"],
            "hit_bits_at_k": rows,
            "entropy_bits": [_finite(v, "entropy") for v in measurement["entropy_bits"]],
            "nll_per_position": [_finite(v, "position nll")
                                 for v in measurement["nll_per_position"]],
            "train_loss": None if train_loss is None else _finite(train_loss, "train_loss"),
        })
        if self.live:
            self._publish()

    def finish(self, best_step: Optional[int] = None) -> None:
        if not self.steps or int(self.steps[0]["step"]) != 0:
            raise ValueError("trace 缺少 t=0 基线")
        self.run["best_step"] = None if best_step is None else int(best_step)
        self._publish()

    def _publish(self) -> None:
        artifact = {
            "schema": SCHEMA,
            "meta": {
                "created_at": _now_iso(),
                "construction": "training_trace",
                "atlas_version": "0.1.0",
            },
            "bindings": self.bindings,
            "run": self.run,
            "steps": self.steps,
        }
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        handle, tmp = tempfile.mkstemp(prefix=".trace-", suffix=".json",
                                       dir=directory)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(artifact, stream, ensure_ascii=False,
                          allow_nan=False, separators=(",", ":"))
                stream.write("\n")
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
