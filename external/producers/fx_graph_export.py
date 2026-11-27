"""模型前端：把 torch 计算图**机械地**导出成 IR 模型描述（设计 §3.1 / §4 / §5 阶段 4）。

位置：这是 IR 的**生产者**，不是 Atlas 核心的组成部分——它不被 `atlas_runtime` import，
不由 `atlas` 直接调用，只负责"写 IR → 交给 CLI"。与人类用户同级。

为什么需要它（PY-5）：以前 Python 靠**名字**认出模型内部——`infer_role` 比较 `q_proj/c_attn/
gate_proj`、`_PROJ` 名字表、`_looks_rotary` 看类名、层号靠正则 `(layers|blk|h)[._](\\d+)`、
家族键表按 `llama/qwen2/…` 维护。那违反 ATLAS.md §1.4「不得按名字判能力」与判据 1「任意模型
能作为对象进入」：换个命名的 Transformer、任何非 Transformer 模型在探针看来几乎不存在。

本文件只做一件事：走计算图，把**数据流**（谁缩并了谁、谁逐元素乘了谁、形状怎么变）写成
`atlas.model_graph/1`。它不认识任何架构词汇：

* 节点类型来自 fx 的通用算子语义（`aten.*` 的目标函数 → 数据流原语），未知的一律
  `other` 并在 `attrs.op` 里**原样保留**原始算子名，不丢信息；
* 追不动的子模块记 `missing`，写清缺什么（§2.5 要求识别不了时报缺，不归进 `other` 了事）；
* 层/重复结构不在这里判定——那是 `structure` 组件对同构子图的工作，需要结构证据。

字段与必填项以 `atlas schema --all --out schemas` 生成的契约为准（PY-7：Python 不手写 schema）。

已知边界（不粉饰）：

* **融合核不展开**。`aten.scaled_dot_product_attention` 这类融合算子在本图上是一个
  `contract` 节点，内部那条 softmax 分布看不见；此时结构模式匹配会给出 `missing`
  （缺「分布未展开」）而不是猜一个角色。要拿回内部结构需要 `torch.export` 的核分解，
  那是后续工作，不在这里假称已支持。
* **Python 控制流依赖具体值时 fx 追不动**（例如按张量值分支）。这类模块整个记
  `missing`，只导出参数与形状事实。
* `attrs.target` / `attrs.container` 里**保留**原始 fx 名字与路径：那是溯源，不是判据。
  角色只从 `kind` + 边 + 形状得出，改名不影响识别（`integration/tests/test_graph_export_producer.py` 钉住这一点）。

用法::

    python3 external/producers/fx_graph_export.py --module <hf_dir_or_python_spec> \\
        --out work/.../model_graph.json [--sample-shape 1,8]

`--module` 只接受**通用**入口（本地目录、`nn.Module` 的 import 路径）；这里没有任何
模型家族分支，也没有网络下载：拿不到权重就导出参数与结构事实，拿不到图就记 missing。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

# 数据流原语（通用，不含任何架构词汇）。键是**通用算子语义片段**，不是模型模块名。
# 匹配顺序敏感：越具体的放越前。`other` 兜底保留原 op 名，因此这不是能力闸门。
OP_PRIMITIVES = (
    ("matmul", "contract"),
    ("mm", "contract"),
    ("bmm", "contract"),
    ("addmv", "contract"),
    ("addbmm", "contract"),
    ("linear", "contract"),
    ("conv", "contract"),
    ("einsum", "contract"),
    ("scaled_dot", "contract"),
    ("embedding", "lookup"),
    ("index_select", "gather"),
    ("gather", "gather"),
    ("take_along", "gather"),
    ("scatter", "scatter"),
    ("softmax", "softmax"),
    ("log_softmax", "softmax"),
    ("layer_norm", "normalize"),
    ("group_norm", "normalize"),
    ("batch_norm", "normalize"),
    ("instance_norm", "normalize"),
    ("_rms_norm", "normalize"),
    ("rmsnorm", "normalize"),
    ("norm", "normalize"),
    ("sum", "reduce"),
    ("mean", "reduce"),
    ("pool", "reduce"),
    ("amax", "reduce"),
    ("amin", "reduce"),
    ("max", "reduce"),
    ("min", "reduce"),
    ("prod", "reduce"),
    ("mul", "element_wise"),
    ("add", "element_wise"),
    ("sub", "element_wise"),
    ("div", "element_wise"),
    ("pow", "element_wise"),
    ("exp", "element_wise"),
    ("log", "element_wise"),
    ("rsqrt", "element_wise"),
    ("sqrt", "element_wise"),
    ("clamp", "element_wise"),
    ("flatten", "element_wise"),
    ("neg", "element_wise"),
    ("relu", "activation"),
    ("gelu", "activation"),
    ("silu", "activation"),
    ("sigmoid", "activation"),
    ("tanh", "activation"),
    ("dropout", "element_wise"),
    ("cat", "element_wise"),
    ("stack", "element_wise"),
    ("transpose", "element_wise"),
    ("permute", "element_wise"),
    ("reshape", "element_wise"),
    ("view", "element_wise"),
    ("contiguous", "element_wise"),
    ("to", "element_wise"),
    ("getattr", "parameter"),
    ("getitem", "gather"),
    ("size", "constant"),
    ("arange", "constant"),
    ("zeros", "constant"),
    ("ones", "constant"),
)

#: fx 里代表「读参数/缓冲」的目标类型 → 参数对象节点。
PARAM_KINDS = ("parameter", "buffer")

#: Python 对象 repr 里的进程地址；不可复算，导出前一律剥掉（见 `_without_address`）。
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def primitive_of(op_name: str) -> str:
    """通用算子名 → 数据流原语。认不出来就是 `other`，原始名字保留在 attrs.op。"""
    text = (op_name or "").lower().replace(".", "_")
    for needle, kind in OP_PRIMITIVES:
        if needle in text:
            return kind
    return "other"


def _digest(parts) -> str:
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _shape_of(node) -> list:
    """fx 节点元数据里的形状；没有就返回空列表（**不猜**）。

    来源按可信度：``tensor`` / ``val``（前端显式写的）优先，其次
    ``tensor_meta``（``ShapeProp`` 在样例输入上**真实推出**的）。两者都没有就是空表，
    在结构匹配里是 ``missing``，不是「这个子图不是这个角色」。
    """
    meta = node.meta or {}
    for key in ("tensor", "val", "tensor_meta"):
        arg = meta.get(key)
        shape = getattr(arg, "shape", None)
        if shape is not None:
            return [int(dim) for dim in shape]
    return []


def export_graph(module, sample_args=(), sample_kwargs=None, model_digest: str = "") -> dict:
    """走计算图导出 IR 模型描述。

    返回 `atlas.model_graph/1` 形态的 dict：`nodes` 只说数据流，`missing` 说追不动的部分。
    `call_module` 递归下钻后**拼接**进同一张图：子图的入口占位接上父节点的输入，
    子图里没有被引用的最后一个节点成为该子模块的输出。
    """
    import torch
    from torch import fx

    missing = []
    nodes = []

    def add(kind, inputs, attrs, shape, origin) -> str:
        node_id = "n%d" % len(nodes)
        # 只接受**已登记的节点 id**；父图传进来的实参张量不是图节点，不能成为边。
        nodes.append({"id": node_id, "kind": kind,
                      "inputs": [ref for ref in inputs if isinstance(ref, str)],
                      "attrs": attrs, "shape": shape, "origin": origin})
        return node_id

    def trace(target, example_inputs=()):
        try:
            graph = fx.Tracer().trace(target, concrete_args=sample_kwargs or {})
            graph.lint()
        except Exception as error:                              # noqa: BLE001 - 追不动就记 missing
            return None, "%s: %s" % (type(error).__name__,
                                     str(error).splitlines()[0] if str(error) else "")
        if example_inputs:
            # 形状是结构事实（不是名字）：在样例输入上真实跑一次前向把形状推出来。
            # 推不出来就保留空形状并记 missing —— 不猜、不造一个「大概像」的形状。
            try:
                from torch.fx import GraphModule
                from torch.fx.passes.shape_prop import ShapeProp

                ShapeProp(GraphModule(target, graph)).propagate(*example_inputs)
            except Exception as error:                          # noqa: BLE001
                detail = str(error).splitlines()[0] if str(error) else ""
                missing.append({
                    "what": "shape_propagation",
                    "expected": "样例输入上的形状传播（输入形状取自已导出的上游节点）",
                    "found": "%s: %s" % (type(error).__name__, detail[:200]),
                    "needs": "可传播形状的样例输入（dtype / device / 参数个数都要对得上）",
                    "unlocks": "补上后节点带命名轴形状，norm 类等要求 needs_shape 的模式才能判定；"
                               "在此之前这些子图在匹配里是 missing，不是被编一个角色",
                    "retained": "数据流节点与边照旧保留；本条只影响 shape 字段",
                })
        return graph, None

    def walk(target, incoming, prefix, example=None):
        """把 `target` 的前向图并进大图；返回它的输出节点 id（None = 没能追）。"""
        graph, failure = trace(target, example or ())
        if graph is None:
            # ATLAS.md §1.4：延迟态必须点名「缺什么 / 补上能走到哪 / 已算出什么」。
            # 三要素都来自本次真实失败与已组装事实：不写死模型名、家族名或实验名
            # （禁止项 2/4），也不把 missing 当成角色判定（structure.non_authorities）。
            where = prefix or "root"
            missing.append({
                "what": "compute_graph",
                "expected": "可追踪的前向图（%s）" % where,
                "found": failure,
                "needs": "可追踪的前向图；本次追踪失败为 %s" % failure,
                "unlocks": "补上该失败所缺的追踪能力后，可得到 %s 的数据流节点，"
                           "再交 structure.pattern.match 按结构判定；未命中的子图仍保持"
                           "可寻址对象，不被编造角色" % where,
                "retained": "参数与容器事实继续由 _assemble 写入 parameters / buffers；"
                            "已导出的数据流节点（若有）全部保留，本条不产生任何角色判定",
            })
            return None
        by_fx = {}
        outputs = []
        for node in graph.nodes:
            attrs = {"graph_name": node.name, "target": _plain(node.target),
                     "fx_kind": node.op}
            if prefix:
                attrs["container"] = prefix
            shape = _shape_of(node)
            refs = [by_fx.get(arg.name) for arg in node.all_input_nodes]
            if node.op == "output":
                # fx 的 output 节点是"返回哪一条"的标记，不是一次计算：
                # 把它当成节点会在每个子模块后面多出一条假边（linear → other(output)），
                # 数据流因此对不上结构模式。这里只把它指向的子节点作为子图出口。
                tail = [ref for ref in refs if ref]
                by_fx[node.name] = tail[-1] if tail else add(
                    "other", refs, dict(attrs, role="output"), shape, node.name)
            elif node.op == "placeholder":
                # 子图的入口 = 父图喂进来的输入；根图的入口 = 前向参数。
                by_fx[node.name] = incoming[0] if incoming else add(
                    "constant", [], {"role": "input", **attrs}, shape, node.name)
            elif node.op == "get_attr":
                by_fx[node.name] = add("parameter", [], dict(attrs, param=str(node.target)),
                                       shape, node.name)
            elif node.op == "call_module":
                sub = _get_submodule(target, node.target)
                if sub is None:
                    missing.append({"what": "subgraph", "expected": "模块树上的 %s" % node.target,
                                    "found": "取不到对象"})
                    by_fx[node.name] = add("other", refs, dict(attrs, opaque=True), shape, node.name)
                    continue
                # 子模块的样例输入形状取自已导出的上游节点（父图已做过形状传播）。
                # 拿不到完整形状就不传样例，子图保留空形状（missing），不猜。
                sub_example = []
                for arg in node.all_input_nodes:
                    meta = (arg.meta or {}).get("tensor_meta")
                    dims = getattr(meta, "shape", None)
                    if dims is None:
                        sub_example = None
                        break
                    sub_example.append(torch.zeros(
                        tuple(int(d) for d in dims),
                        dtype=getattr(meta, "dtype", None) or torch.float32))
                nested = walk(sub, refs,
                              "%s.%s" % (prefix, node.target) if prefix else node.target,
                              sub_example)
                if nested is None:
                    by_fx[node.name] = add("other", refs, dict(attrs, opaque=True), shape, node.name)
                else:
                    by_fx[node.name] = nested
            elif node.op in ("call_function", "call_method"):
                by_fx[node.name] = add(primitive_of(_plain(node.target)), refs, attrs, shape, node.name)
            else:
                by_fx[node.name] = add("other", refs, attrs, shape, node.name)
        for name, node_id in by_fx.items():
            if not any(node_id in item["inputs"] for item in nodes):
                outputs.append(node_id)
        return outputs[-1] if outputs else None

    root_out = walk(module, [], "", list(sample_args))
    if root_out is None and not nodes:
        # 这是上游追踪失败派生出来的第二条延迟态，同样要携带三要素（§1.4）；
        # 具体失败原因在同文档的 compute_graph 条目里，不在本条重复编造。
        missing.append({
            "what": "compute_graph",
            "expected": "至少一个数据流节点",
            "found": "图为空",
            "needs": "至少一个可追踪的数据流节点；具体追踪失败见同文档其它 compute_graph 条目",
            "unlocks": "补上上游追踪能力后可得到完整数据流图，再交 structure.pattern.match 判定；"
                       "在此之前不分配角色",
            "retained": "参数与容器事实保留在 parameters / buffers；本次无数据流节点、无角色判定",
        })
    return _assemble(module, model_digest, nodes, missing)


def _get_submodule(module, dotted: str):
    """按 fx 给的点号路径取对象——这是图的寻址，不是按名字判断能力。"""
    target = module
    for part in str(dotted).split("."):
        if not part or part == "":
            continue
        target = getattr(target, part, None)
        if target is None:
            return None
    return target


def _without_address(text: str) -> str:
    """剥掉 `<... at 0x7f...>` 里的进程地址。

    地址不是信息：它在任何别的一次运行里都指不回来，换一次进程就换一个值。
    它留在文档里会把整篇 `atlas.model_graph/1` 的内容摘要一起改掉 ——
    同一份模型两次导出得到两个摘要 ⇒ 摘要不能当身份、跨运行比较一律落 `incomparable`
    （实测：`work/ir_python_standard_20261101/structure_e2e/annotation.json` 里
    `inputs.graph` 每跑一次测试就变一次）。其余原文照留。
    """
    return _ADDRESS.sub("", text)


def _plain(target) -> str:
    """fx target 可能是函数/builtin/str；统一成**可复算**的原始算子名（保留信息）。

    只走 `str()`，不用 `__module__.__qualname__` 重写：`OP_PRIMITIVES` 是按子串判原语的，
    换成限定名会让 `operator.getitem` 这类文本先撞上更短的片段而改判（分类跟着变 ⇒
    数据流结论变），这一步不偷改动物的语义。
    """
    try:
        text = str(target)
    except Exception:                                          # noqa: BLE001
        text = repr(target)
    return _without_address(text)


def _axes(nodes) -> list:
    """从导出的形状里得到轴事实：只报告「有 k 条维长」，不命名（命名是口径的事）。"""
    ranks = {}
    for item in nodes:
        for dim in item.get("shape") or []:
            ranks[dim] = ranks.get(dim, 0) + 1
    return [{"len": dim, "uses": uses} for dim, uses in sorted(ranks.items())]


def _assemble(module, model_digest: str, nodes, missing) -> dict:
    import torch                                               # 惰性
    params = []
    for name, param in module.named_parameters(recurse=True):
        params.append({"name": name, "shape": list(param.shape), "dtype": str(param.dtype),
                       "requires_grad": bool(param.requires_grad)})
    buffers = []
    for name, buf in module.named_buffers(recurse=True):
        buffers.append({"name": name, "shape": list(buf.shape), "dtype": str(buf.dtype)})
    return {
        "schema": MODEL_GRAPH_SCHEMA,
        "model_digest": model_digest or _digest([item["shape"] for item in params]),
        "nodes": nodes,
        "axes": _axes(nodes),
        "parameters": params,
        "buffers": buffers,
        "missing": missing,
        "dtype_default": str(torch.get_default_dtype()),
    }


def load_module(spec: str):
    """通用加载入口：本地目录（safetensors/权重 + config）或 `pkg.mod:Class(**kwargs)`。

    这里没有家族分支：不认识的东西就不认识，明确报错而不是套模板。
    """
    import importlib

    if os.path.isdir(spec):
        from transformers import AutoModel                  # 通用 HF 入口，不是家族表
        return AutoModel.from_pretrained(spec)
    if ":" not in spec:
        raise SystemExit("--module 需要是本地目录或 `pkg.mod:Factory`；收到 %r" % spec)
    module_name, _, factory = spec.partition(":")
    holder = importlib.import_module(module_name)
    target = holder
    for part in factory.split("."):
        target = getattr(target, part)
    return target() if callable(target) else target


MODEL_GRAPH_SCHEMA = "atlas.model_graph/1"


def main() -> int:
    parser = argparse.ArgumentParser(description="torch 计算图 → IR 模型描述（IR 生产者）")
    parser.add_argument("--module", required=True, help="本地模型目录或 `pkg.mod:Factory`")
    parser.add_argument("--out", required=True, help="输出 model_graph.json")
    parser.add_argument("--sample-shape", default="1,8", help="前向样本形状，逗号分隔")
    parser.add_argument("--model-digest", default="", help="模型内容摘要（由调用方给，不在这猜）")
    args = parser.parse_args()

    import torch

    module = load_module(args.module).eval()
    dims = [int(x) for x in args.sample_shape.split(",") if x.strip()]
    sample = torch.zeros(*dims, dtype=torch.get_default_dtype()) if dims else None
    with torch.no_grad():
        graph = export_graph(module, sample_args=(sample,) if sample is not None else (),
                             model_digest=args.model_digest)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(graph, handle, ensure_ascii=False, indent=1)
    print("导出 %s：%d 个数据流节点，%d 条 missing" % (args.out, len(graph["nodes"]), len(graph["missing"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
